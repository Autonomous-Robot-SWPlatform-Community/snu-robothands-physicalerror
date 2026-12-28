# Physical Error Handling: System Architecture

## 1. Overview

The physical error handling component of the RobotHands project addresses potentially unsafe robot behavior during task execution. This document describes the logical architecture for integrating physical state monitoring, risk assessment, and corrective control into a robotic control system.

## 2. Functional Components

| Component | Responsibility | Information exchanged |
| --- | --- | --- |
| State acquisition | Provide the physical state required for safety assessment | Joint positions, velocities, timestamps |
| Nominal controller | Generate commands for task execution | Candidate control commands |
| Risk assessment | Evaluate physical state and applicable safety constraints | State estimates, risk indicators |
| Response management | Select an appropriate response when a safety condition is violated | Response requests, control mode |
| Control interface | Deliver the selected control command to the robot | Command values, execution status |
| Event logging | Preserve information for diagnosis and reproducibility | State samples, decisions, event timestamps |

These components describe functional responsibilities rather than a one-to-one mapping to source files or processes.

## 3. Logical Architecture

```mermaid
flowchart LR
    A[Robot state] --> C[Risk assessment]
    B[Nominal controller] --> C
    B --> D[Response management]
    C --> D
    D --> E[Control interface]
    E --> F[Robot]
    F --> A
    C --> G[Event logging]
    D --> G
```

The nominal controller and safety-related functions have distinct responsibilities. Risk assessment provides information used by response management; it does not directly change the robot's physical state. The control interface is responsible for applying the selected command.

## 4. Interface Considerations

State and command representations should use consistent units, coordinate frames, joint ordering, and timestamps. State acquisition and command generation may operate at different rates; the age of a state sample should therefore be considered when evaluating a safety condition.

The response interface should distinguish a request for corrective control from confirmation that the corrective command has been applied. This distinction supports analysis of control-switching latency and helps identify timing-related failures.

## 5. Integration Considerations

- Define ownership of command generation and control-mode transitions.
- Make safety constraints and configuration parameters explicit.
- Keep monitoring, decision-making, and actuation responsibilities distinguishable.
- Preserve enough diagnostic information to trace a safety-related decision to its input state.
