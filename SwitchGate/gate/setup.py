from setuptools import find_packages, setup
from pathlib import Path

package_name = 'resource_admission_gate'

etri_data_files = []
etri_directory = Path('config/etri')
if etri_directory.is_dir():
    for directory in sorted({path.parent for path in etri_directory.rglob('*') if path.is_file()}):
        etri_data_files.append(('share/' + package_name + '/' + directory.as_posix(),
                                [str(path) for path in sorted(directory.iterdir()) if path.is_file()]))

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    package_data={'resource_admission_gate.act_runtime': ['LICENSE_ACT.txt', 'LICENSE_DETR.txt', 'README.md']},
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/defaults.yaml']),
    ] + etri_data_files,
    install_requires=['setuptools'],
    python_requires='>=3.8',
    zip_safe=True,
    maintainer='GPU experiment maintainers',
    maintainer_email='maintainer@example.com',
    description='Serial admission policy and replaceable GPU executor.',
    license='Apache-2.0 AND MIT',
    entry_points={'console_scripts': [
        'resource_admission_gate = resource_admission_gate.node:main',
    ]},
)
