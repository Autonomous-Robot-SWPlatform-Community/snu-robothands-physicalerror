"""Thread-safe bounded admission queues and a single non-preempting worker.

Non-preemption here is a software policy over entire jobs, not a property
of GPU hardware. Wall time is used only for exchanged timestamps; elapsed
durations and local decision deadlines use a monotonic clock.
"""

from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass
import math
import json
import threading
import time
import uuid

from .executors import ExecutorUnavailableError


class SystemClock:
    def unix_ns(self):
        return time.time_ns()

    def monotonic_ns(self):
        return time.monotonic_ns()


def integer(value, name, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(name + ' must be an integer')
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(name + ' is outside configured bounds')
    return value


def number(value, name, minimum=0.0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + ' must be a finite number')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(name + ' is outside configured bounds')
    return float(value)


def identifier(value, name):
    if not isinstance(value, str) or not value or len(value) > 160:
        raise ValueError(name + ' must be a nonempty string of at most 160 characters')
    return value


@dataclass(frozen=True)
class GateConfig:
    decision_mode: str = 'external'
    normal_queue_limit: int = 100
    backup_queue_limit: int = 10
    history_limit: int = 1000
    decision_limit: int = 1000
    cancelled_session_limit: int = 1000
    event_queue_limit: int = 2000
    max_matrix_size: int = 4096
    max_iterations: int = 10000
    max_warmup_iterations: int = 100
    max_decision_validity_ms: float = 60000.0
    decision_future_tolerance_ms: float = 100.0
    max_result_details_bytes: int = 65536

    def __post_init__(self):
        if self.decision_mode not in ('external', 'bypass'):
            raise ValueError('decision_mode must be external or bypass')
        for name in ('normal_queue_limit', 'backup_queue_limit', 'history_limit',
                     'decision_limit', 'cancelled_session_limit', 'event_queue_limit',
                     'max_matrix_size', 'max_iterations'):
            integer(getattr(self, name), name, 1)
        integer(self.max_warmup_iterations, 'max_warmup_iterations')
        integer(self.max_result_details_bytes, 'max_result_details_bytes', 256, 1048576)
        number(self.max_decision_validity_ms, 'max_decision_validity_ms', 0.001)
        number(self.decision_future_tolerance_ms, 'decision_future_tolerance_ms')


class AdmissionGate:
    def __init__(self, executor, config=None, clock=None, autostart=True):
        self.config = config or GateConfig()
        self.executor = executor
        self.clock = clock or SystemClock()
        self.gate_instance_id = uuid.uuid4().hex
        self._cv = threading.Condition(threading.RLock())
        self._normal = OrderedDict()
        self._backup = OrderedDict()
        self._history = OrderedDict()
        self._decisions = OrderedDict()
        self._cancelled_sessions = OrderedDict()
        self._events = deque(maxlen=self.config.event_queue_limit)
        self._events_dropped = 0
        self._event_seq = 0
        self._state_seq = 0
        self._running = None
        self._mode = 'normal'
        self._ready = False
        self._initialization_error = None
        self._closing = False
        self._last_completion = None
        self._last_failure = None
        self._thread = None
        if autostart:
            self._thread = threading.Thread(target=self._worker, name='resource-gate-worker', daemon=False)
            self._thread.start()
        else:
            self._initialize()

    @staticmethod
    def _remember(mapping, key, value, limit):
        mapping[key] = value
        mapping.move_to_end(key)
        while len(mapping) > limit:
            mapping.popitem(last=False)

    def _event(self, event_type, request=None, **fields):
        self._event_seq += 1
        event = {'schema_version': 1, 'gate_instance_id': self.gate_instance_id,
                 'event_seq': self._event_seq, 'event_type': event_type,
                 'at_unix_ns': self.clock.unix_ns()}
        if request:
            for key in ('job_id', 'kind', 'producer_id', 'session_id',
                        'target_duration_ms', 'expected_duration_ms', 'workload'):
                if key in request:
                    event[key] = deepcopy(request[key])
        event.update(fields)
        if len(self._events) == self._events.maxlen:
            self._events_dropped += 1
        self._events.append(event)
        return event

    def _request(self, message):
        if (not isinstance(message, dict) or type(message.get('schema_version')) is not int
                or message['schema_version'] != 1):
            raise ValueError('request must be a schema_version=1 object')
        request = {key: identifier(message.get(key), key)
                   for key in ('job_id', 'producer_id', 'session_id')}
        if message.get('kind') not in ('normal', 'calibration', 'backup'):
            raise ValueError('kind must be normal, calibration, or backup')
        request.update(schema_version=1, kind=message['kind'])
        request['submitted_at_unix_ns'] = integer(message.get('submitted_at_unix_ns'), 'submitted_at_unix_ns')
        for key in ('target_duration_ms', 'expected_duration_ms'):
            value = message.get(key)
            request[key] = None if value is None else number(value, key, 0.001, 3600000.0)
        work = message.get('workload')
        if not isinstance(work, dict):
            raise ValueError('workload must be an object')
        work_type = work.get('type', 'synthetic_matmul')
        if work_type == 'synthetic_matmul':
            request['workload'] = {
                'matrix_size': integer(work.get('matrix_size'), 'matrix_size', 1, self.config.max_matrix_size),
                'iterations': integer(work.get('iterations'), 'iterations', 1, self.config.max_iterations),
                'warmup_iterations': integer(work.get('warmup_iterations', 0), 'warmup_iterations', 0,
                                             self.config.max_warmup_iterations)}
            if 'type' in work:
                request['workload']['type'] = work_type
        elif work_type == 'trajectory':
            validator = getattr(self.executor, 'validate_workload', None)
            if callable(validator):
                request['workload'] = deepcopy(validator(work))
            else:
                from .trajectory import validate_planning_request
                request['workload'] = {'type': 'trajectory',
                                       'planning': deepcopy(validate_planning_request(work.get('planning')))}
        elif work_type == 'act_inference':
            validator = getattr(self.executor, 'validate_workload', None)
            if ('act_inference' in getattr(self.executor, 'accepted_workload_types', ())
                    and callable(validator)):
                request['workload'] = deepcopy(validator(work))
            else:
                from .act_executor import ActInferenceExecutor
                request['workload'] = ActInferenceExecutor(
                    {'mode': 'architecture_only'}).validate_workload(work)
        else:
            raise ValueError('workload.type must be synthetic_matmul, trajectory, or act_inference')
        return request

    def submit(self, message):
        request = self._request(message)
        with self._cv:
            accepted_types = getattr(self.executor, 'accepted_workload_types', ('synthetic_matmul',))
            if request['workload'].get('type', 'synthetic_matmul') not in accepted_types:
                self._event('rejected', request, reason='backend_workload_mismatch',
                            backend=self.executor.backend)
                return False
            job_id = request['job_id']
            if (job_id in self._normal or job_id in self._backup or job_id in self._history
                    or (self._running and self._running['job_id'] == job_id)):
                self._event('duplicate', request, reason='duplicate_job_id')
                return False
            if self._closing:
                self._event('rejected', request, reason='gate_stopping')
                return False
            if (request['producer_id'], request['session_id']) in self._cancelled_sessions:
                self._event('rejected', request, reason='session_cancelled')
                return False
            is_backup = request['kind'] == 'backup'
            if is_backup:
                # A valid backup request latches safety mode even if its queue is full.
                self._mode = 'backup_latched'
            queue = self._backup if is_backup else self._normal
            limit = self.config.backup_queue_limit if is_backup else self.config.normal_queue_limit
            if len(queue) >= limit:
                self._event('rejected', request, reason='queue_full')
                return False
            request['_received_mono_ns'] = self.clock.monotonic_ns()
            queue[job_id] = request
            self._event('accepted', request)
            self._cv.notify_all()
            return True

    def decide(self, message):
        if (not isinstance(message, dict) or type(message.get('schema_version')) is not int
                or message['schema_version'] != 1):
            raise ValueError('decision must be a schema_version=1 object')
        job_id = identifier(message.get('job_id'), 'job_id')
        if not isinstance(message.get('allow'), bool):
            raise ValueError('allow must be boolean')
        generated = integer(message.get('generated_at_unix_ns'), 'generated_at_unix_ns')
        ttl = number(message.get('valid_for_ms'), 'valid_for_ms', 0.001,
                     self.config.max_decision_validity_ms)
        with self._cv:
            now = self.clock.unix_ns()
            if generated > now + self.config.decision_future_tolerance_ms * 1e6:
                raise ValueError('decision generated too far in the future; synchronize wall clocks')
            previous = self._decisions.get(job_id)
            if previous and generated <= previous['generated_at_unix_ns']:
                return False
            expiration = generated + int(ttl * 1e6)
            # Cap local lifetime at TTL, including tolerated positive wall skew.
            remaining_ns = max(0, min(int(ttl * 1e6), expiration - now))
            decision = {'allow': message['allow'], 'generated_at_unix_ns': generated,
                        'expires_at_unix_ns': expiration,
                        'deadline_mono_ns': self.clock.monotonic_ns() + remaining_ns}
            self._remember(self._decisions, job_id, decision, self.config.decision_limit)
            self._cv.notify_all()
            return True

    def _allowed(self, job_id):
        if self.config.decision_mode == 'bypass':
            return True
        decision = self._decisions.get(job_id)
        return bool(decision and decision['allow']
                    and self.clock.unix_ns() >= decision['generated_at_unix_ns']
                    and self.clock.unix_ns() < decision['expires_at_unix_ns']
                    and self.clock.monotonic_ns() < decision['deadline_mono_ns'])

    def cancel(self, message):
        if (not isinstance(message, dict) or type(message.get('schema_version')) is not int
                or message['schema_version'] != 1):
            raise ValueError('cancel must be a schema_version=1 object')
        ids = message.get('job_ids')
        session = None
        if ids is not None:
            if not isinstance(ids, list) or len(ids) > self.config.normal_queue_limit + self.config.backup_queue_limit:
                raise ValueError('job_ids must be a bounded list')
            ids = {identifier(job_id, 'job_id') for job_id in ids}
        else:
            session = (identifier(message.get('producer_id'), 'producer_id'),
                       identifier(message.get('session_id'), 'session_id'))
        with self._cv:
            if session:
                self._remember(self._cancelled_sessions, session, True, self.config.cancelled_session_limit)
            cancelled = []
            for queue in (self._normal, self._backup):
                for job_id, request in list(queue.items()):
                    if ((ids is not None and job_id in ids)
                            or (session and (request['producer_id'], request['session_id']) == session)):
                        del queue[job_id]
                        cancelled.append(job_id)
                        self._finish_history(request)
                        self._event('cancelled', request, reason='requested')
            self._cv.notify_all()
            return cancelled

    def resume_normal(self):
        with self._cv:
            if self._running or self._backup or self._closing:
                return False
            self._mode = 'normal'
            self._event('mode_changed', mode=self._mode)
            self._cv.notify_all()
            return True

    def _finish_history(self, request):
        self._decisions.pop(request['job_id'], None)
        self._remember(self._history, request['job_id'], True, self.config.history_limit)

    def _initialize(self):
        try:
            self.executor.initialize()
            with self._cv:
                self._ready = True
                self._event('executor_ready', backend=self.executor.backend)
                self._cv.notify_all()
        except Exception as exc:
            with self._cv:
                self._initialization_error = str(exc)
                self._event('executor_failed', backend=self.executor.backend, error=str(exc))
                self._cv.notify_all()

    def _take(self):
        # Caller holds condition lock. Selection and running commit are atomic
        # against backup requests, cancellation, and decision changes.
        if self._closing or not self._ready or self._running:
            return None
        request = None
        if self._backup:
            _, request = self._backup.popitem(last=False)
        elif self._mode == 'normal':
            for job_id in self._normal:
                if self._allowed(job_id):
                    request = self._normal.pop(job_id)
                    break
        if request is None:
            return None
        request['_started_mono_ns'] = self.clock.monotonic_ns()
        request['started_at_unix_ns'] = self.clock.unix_ns()
        request['queue_wait_ms'] = max(0.0, (request['_started_mono_ns'] - request['_received_mono_ns']) / 1e6)
        self._running = request
        self._event('started', request, started_at_unix_ns=request['started_at_unix_ns'],
                    queue_wait_ms=request['queue_wait_ms'], backend=self.executor.backend)
        return request

    def _execute(self, request):
        failure = None
        details = None
        try:
            result = self.executor.execute(deepcopy(request))
            actual = number(result.actual_execution_ms, 'actual_execution_ms')
            preparation = number(result.preparation_ms, 'preparation_ms')
            details = self._result_details(getattr(result, 'details', None))
        except Exception as exc:
            failure = exc
        with self._cv:
            if failure is None:
                occupancy = max(0.0, (self.clock.monotonic_ns() - request['_started_mono_ns']) / 1e6)
                event = self._event('completed', request, backend=self.executor.backend,
                                    started_at_unix_ns=request['started_at_unix_ns'],
                                    completed_at_unix_ns=self.clock.unix_ns(),
                                    actual_execution_ms=actual, preparation_ms=preparation,
                                    occupancy_ms=occupancy, queue_wait_ms=request['queue_wait_ms'],
                                    **({'details': details} if details is not None else {}))
                self._last_completion = deepcopy(event)
            else:
                unavailable = isinstance(failure, ExecutorUnavailableError)
                if unavailable:
                    self._ready = False
                    self._initialization_error = str(failure)
                failure_fields = {}
                try:
                    failure_details = self._result_details(getattr(failure, 'details', None))
                    if failure_details is not None:
                        failure_fields['details'] = failure_details
                    failure_actual = getattr(failure, 'actual_execution_ms', None)
                    if failure_actual is not None:
                        failure_fields['actual_execution_ms'] = number(failure_actual, 'actual_execution_ms')
                except (TypeError, ValueError, OverflowError) as exc:
                    failure_fields = {'details_error': str(exc)}
                self._last_failure = self._event('failed', request, backend=self.executor.backend,
                                                error=str(failure), executor_unavailable=unavailable,
                                                failed_at_unix_ns=self.clock.unix_ns(),
                                                queue_wait_ms=request['queue_wait_ms'], **failure_fields)
            # Terminal event and running-state removal form one atomic transition.
            self._finish_history(request)
            self._running = None
            self._cv.notify_all()

    def _result_details(self, details):
        if details is None:
            return None
        if not isinstance(details, dict):
            raise ValueError('executor result details must be an object')
        encoded = json.dumps(details, allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(encoded) > self.config.max_result_details_bytes:
            raise ValueError('executor result details exceed max_result_details_bytes')
        return deepcopy(details)

    def dispatch_once(self):
        """Synchronous test hook; never use concurrently with the worker."""
        if self._thread is not None:
            raise RuntimeError('dispatch_once is only available with autostart=False')
        with self._cv:
            request = self._take()
        if request:
            self._execute(request)
            return True
        return False

    def _worker(self):
        self._initialize()
        try:
            while True:
                with self._cv:
                    if self._closing:
                        break
                    request = self._take()
                    if request is None:
                        self._cv.wait(timeout=0.05)
                        continue
                self._execute(request)
        finally:
            self.executor.close()
            with self._cv:
                self._ready = False

    def snapshot(self):
        with self._cv:
            self._state_seq += 1
            running = None
            if self._running:
                running = self._summary(self._running)
                running['started_at_unix_ns'] = self._running['started_at_unix_ns']
                running['elapsed_ms'] = max(0.0, (self.clock.monotonic_ns() - self._running['_started_mono_ns']) / 1e6)
            return {'schema_version': 1, 'gate_instance_id': self.gate_instance_id,
                    'state_seq': self._state_seq, 'updated_at_unix_ns': self.clock.unix_ns(),
                    'executor_ready': self._ready, 'backend': self.executor.backend,
                    'decision_mode': self.config.decision_mode, 'mode': self._mode,
                    'running': running,
                    'normal_queue': [self._summary(job, admission=True) for job in self._normal.values()],
                    'backup_queue': [self._summary(job) for job in self._backup.values()],
                    'last_completion': deepcopy(self._last_completion),
                    'last_failure': deepcopy(self._last_failure),
                    'initialization_error': self._initialization_error,
                    'events_dropped': self._events_dropped,
                    'stopping': self._closing}

    def _summary(self, request, admission=False):
        result = {key: deepcopy(request[key]) for key in ('job_id', 'kind', 'producer_id',
                  'session_id', 'expected_duration_ms', 'target_duration_ms', 'workload')}
        if admission:
            result['admission'] = ('blocked_by_backup' if self._mode != 'normal' else
                                   'allowed' if self._allowed(request['job_id']) else 'held')
        return result

    def drain_events(self):
        with self._cv:
            events = list(self._events)
            self._events.clear()
            return events

    def shutdown(self, wait=True):
        with self._cv:
            self._closing = True
            for queue in (self._normal, self._backup):
                for request in queue.values():
                    self._finish_history(request)
                    self._event('cancelled', request, reason='gate_stopping')
                queue.clear()
            self._cv.notify_all()
        if self._thread is not None and wait:
            self._thread.join()
        elif self._thread is None:
            self.executor.close()
            with self._cv:
                self._ready = False
