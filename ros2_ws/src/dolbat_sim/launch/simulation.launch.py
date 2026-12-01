"""Run Webots and the four existing Dolbat stages against the front camera."""
from datetime import datetime
import os
from pathlib import Path
from shlex import quote

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from dolbat_sim.world import write_world


def finalization_timeout(_context):
    output_dir = Path(LaunchConfiguration('output_dir').perform(_context)).expanduser()
    if (output_dir / 'summary.json').is_file():
        # Camera writers are closed; a long drive can take minutes to annotate.
        return []
    raise RuntimeError('Webots closed but its controller did not finish writing the run')


def on_exit(event, context, *, name, interactive):
    if context.is_shutdown:
        return []
    if event.returncode == 0 and name == 'sim_driver':
        return [EmitEvent(event=Shutdown(reason=f'{name} finished'))]
    if event.returncode == 0 and name == 'Webots' and interactive:
        # The controller sees step() return -1 and flushes video, CSV and plots.
        # Keep its ROS graph alive until it exits, with a wall-time fallback.
        return [TimerAction(period=30., actions=[OpaqueFunction(function=finalization_timeout)])]
    # An exception in the launch service also makes the parent CLI return nonzero.
    raise RuntimeError(f'{name} exited unexpectedly with status {event.returncode}')


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    port = int(arg('port'))
    if not 1 <= port <= 65535:
        raise ValueError('port must be between 1 and 65535')
    home = Path(os.environ.get('WEBOTS_HOME', '/usr/local/webots')).resolve()
    webots, controller = home / 'webots', home / 'webots-controller'
    if not all(path.is_file() for path in (webots, controller)):
        raise FileNotFoundError(f'Set WEBOTS_HOME to a Webots R2025a installation: {home}')
    output_dir = Path(arg('output_dir')).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f'Choose a new or empty output directory: {output_dir}')
    world_path = output_dir / 'worlds' / 'dolbat.wbt'
    world_path.parent.mkdir()
    step_ms = 42
    write_world(world_path, timestep_ms=step_ms,
                camera_pitch_offset_deg=float(arg('camera_pitch_offset_deg')))

    mode = arg('mode')
    sim_mode = arg('webots_mode')
    if sim_mode == 'auto':
        sim_mode = 'realtime' if mode == 'realtime' else 'fast'
    webots_command = [str(webots), '--mode=' + sim_mode, '--port=' + str(port)]
    batch = arg('webots_batch') == 'true'
    if batch:
        webots_command += ['--batch', '--minimize', '--no-rendering', '--stdout', '--stderr']
    simulator = ExecuteProcess(cmd=webots_command + [str(world_path)], output='screen')

    stages = []
    nodes = ('preprocessing', 'sliding_window', 'path_planning', 'pure_pursuit')
    for name in nodes:
        node = Node(package='dolbat_pipeline', executable=name, output='screen',
                    parameters=[{'camera_profile': 'simulation', 'use_sim_time': True,
                                 'camera_fps': 1000. / step_ms}],
                    arguments=['--ros-args', '--log-level', 'warn'])
        stages.append((name, node))

    def with_env_path(name, path):
        return os.pathsep.join(filter(None, (str(path), os.environ.get(name))))

    controller_env = {
        'WEBOTS_HOME': str(home),
        'PYTHONPATH': with_env_path('PYTHONPATH', home / 'lib/controller/python'),
        'LD_LIBRARY_PATH': with_env_path('LD_LIBRARY_PATH', home / 'lib/controller'),
    }
    frames = int(arg('frames'))
    driver = Node(
        package='dolbat_sim', executable='sim_driver', output='screen',
        sigterm_timeout='30',
        prefix=f'{quote(str(controller))} --protocol=ipc --port={port} --robot-name=dolbat',
        additional_env=controller_env, parameters=[{
            'use_sim_time': True, 'track': arg('track'), 'seed': int(arg('seed')),
            'frames': frames, 'mode': mode, 'view': arg('view'),
            'output_dir': str(output_dir), 'record': arg('record') == 'true',
            'display': not batch if arg('display') == 'auto' else arg('display') == 'true',
            'speed_mps': float(arg('speed_mps')), 'timeout_sec': float(arg('timeout_sec')),
        }],
    )
    processes = stages + [('Webots', simulator), ('sim_driver', driver)]
    handlers = [
        RegisterEventHandler(OnProcessExit(target_action=process, on_exit=lambda event, ctx,
                             name=name: on_exit(event, ctx, name=name, interactive=frames == 0)))
        for name, process in processes
    ]
    def check_connection(_context):
        if not (output_dir / 'telemetry.csv').is_file():
            raise RuntimeError('Webots controller did not connect. Check the Webots log, '
                               'display/OpenGL and the selected port.')
        return []

    startup_check = TimerAction(period=15. + float(arg('timeout_sec')),
                                actions=[OpaqueFunction(function=check_connection)])
    return handlers + [process for _, process in processes] + [startup_check]


def generate_launch_description():
    output = Path.cwd() / 'outputs' / datetime.now().strftime('sim_%Y%m%d_%H%M%S_%f')
    arguments = [
        DeclareLaunchArgument('track', default_value='fixed', choices=['fixed', 'procedural']),
        DeclareLaunchArgument('seed', default_value='7'),
        DeclareLaunchArgument('frames', default_value='0', description='0 runs until the window closes'),
        DeclareLaunchArgument('mode', default_value='sync', choices=['sync', 'realtime']),
        DeclareLaunchArgument('view', default_value='chase', choices=['chase', 'top', 'side', 'driver']),
        DeclareLaunchArgument('output_dir', default_value=str(output)),
        DeclareLaunchArgument('record', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('display', default_value='auto', choices=['auto', 'true', 'false'],
                              description='Show the live perception dashboard; auto enables it for GUI runs'),
        DeclareLaunchArgument('speed_mps', default_value='0.6'),
        DeclareLaunchArgument('timeout_sec', default_value='30.0'),
        DeclareLaunchArgument('camera_pitch_offset_deg', default_value='0.0',
                              description='Change the rendered front camera pitch in degrees for a robustness test'),
        DeclareLaunchArgument('webots_mode', default_value='auto', choices=['auto', 'realtime', 'fast']),
        DeclareLaunchArgument('webots_batch', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('port', default_value='1234'),
    ]
    return LaunchDescription(arguments + [OpaqueFunction(function=start)])
