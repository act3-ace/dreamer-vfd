import abc
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import imageio
import plotly.graph_objects as go

from plotly.basedatatypes import BaseTraceType
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation

from safe_autonomy_simulation.sims.inspection.inspection_points import InspectionPointSet
from safe_autonomy_simulation.sims.spacecraft.point_model import CWHSpacecraft

# from safe_autonomy_simulation.inspection.inspection_points import InspectionPoints
# from safe_autonomy_simulation.spacecraft.point_model import CWHSpacecraft

import itertools

import numpy as np
from scipy.spatial.transform import Rotation as R

PathLike = Union[str, Path]


class PlotlyFigure(abc.ABC):
    """A Plotly figure for interactively visualizing trajectories from an experiment"""

    MAX_DISTANCE: int = 500

    def __init__(
        self,
        data_dict: dict = {},
        rta_enabled: bool = False,  # Couldn't get this to work in time for the deliverable -- need to debug
        plot_rta: bool = False, # Couldn't get this to work in time for the deliverable -- need to debug
        save_dir: Path = Path("/tmp/inspection/"),
        alternative_obs: bool = False,
        normalized_obs: bool = False,
        **kwargs
    ) -> None:
        self.rta_enabled = rta_enabled
        self.plot_rta = plot_rta
        self.agent_geometry = True
        self.rendezvous_markers = False
        self.collision_markers = False
        self.episode_idx = 0
        self.multi_episode_figure = None
        self.figures = {}
        self.episode_steps = {}
        self.episode_data = {}
        self.data_dict = data_dict
        self.platform_count = 1
        self.save_dir = save_dir

        self.alt_obs = alternative_obs
        self.norm_obs = normalized_obs

    @property
    def title_text(self) -> str:
        """Title for the episode visualization figure."""
        return NotImplemented

    def get_episode_idxs_to_plot(self, episode_count: int = None):
        """Returns a list of the indexes of episodes to plot"""
        if episode_count:
            assert episode_count > 0, "Number of episodes to plot can not be smaller than 1."

        # step = max(1, int(np.ceil(self.num_test_cases / episode_count))) if episode_count else 1
        step = 1

        if episode_count:
            episode_rewards = {}
            for episode_idx, data in self.episode_data.items():
                cumulative_reward = np.sum([agent_data['total_reward'] for agent_data in data])
                episode_rewards[episode_idx] = cumulative_reward

            sorted_episodes = sorted(episode_rewards, key=episode_rewards.get, reverse=True)

            self.episodes_to_plot = sorted_episodes[::step]
            self.episodes_to_plot.sort()

        return self.episodes_to_plot

    def get_episode_data(self):
        """Retrieve episode data from eval dataframe and set episode idx"""
        # TODO: move to ThreeDOF class
        data = []

        img_actions = self.data_dict['img_actions']
        img_obs = self.data_dict['img_obs']
        img_rewards = self.data_dict['img_rewards']
        img_values = self.data_dict['img_values']
        img_dones = None
        # Switch to model's output rewards + values
        img_rewards = self.data_dict['model_rewards']
        img_values = self.data_dict['model_values']

        self.episode_steps[0] = min(img_obs.shape[0], img_actions.shape[0])

        agent_data = {
            'positions': [],
            'velocities': [],
            'quaternions': [],
            'sun_vectors': [],
            'bool_arrays': [],
            'thrust_controls': [],
            'moment_controls': [],
            'rta_toggles': [],
            'delta_vs': [],
            'dones': img_dones,
            'total_reward': img_rewards,
            # VFD annotation data
            'rewards': [],
            'values': [],
            'actions': [],
            'num_points_inspected': [],
        }

        mass = 12
        step_size = 10
        num_steps = self.data_dict['img_actions'].shape[0]

        for j in range(num_steps):

            if self.alt_obs:
                # rotate position

                # Given vectors
                v_original = np.array([1, 0, 0])
                v_rotated = img_obs[j, :, 17:20].squeeze().cpu().numpy()

                # Normalize vectors to be safe
                v_original = v_original / np.linalg.norm(v_original)
                v_rotated = v_rotated / np.linalg.norm(v_rotated)

                # Compute rotation axis (cross product) and angle (from dot product)
                axis = np.cross(v_original, v_rotated)
                angle = np.arccos(np.clip(np.dot(v_original, v_rotated), -1.0, 1.0))

                # Handle the case where vectors are nearly aligned (angle ~ 0)
                if np.linalg.norm(axis) < 1e-8:
                    rot = R.identity()
                else:
                    axis = axis / np.linalg.norm(axis)
                    rot = R.from_rotvec(axis * angle)

                # Recover rotation matrix
                rotation_matrix = rot.as_matrix()

                # Given values
                A_position = np.array([0.0, 0.0, 0.0])
                rotated_vector = img_obs[j, :, :3].squeeze().cpu().numpy()  # The result of orientation.inv().apply(A - B)
                if self.norm_obs:
                    rotated_vector *= 100.0

                orientation = rot

                # Compute B_position
                position = A_position - orientation.apply(rotated_vector)

            else:
                position = img_obs[j, :, :3].squeeze().cpu().numpy()
                orientation = Rotation.from_euler([1,0,0]) # TODO: fix dummy placeholder
                if self.norm_obs:
                    position *= 100.0


            # Read position, velocity and quaternion data
            # position = img_obs[j, :, :3].squeeze().cpu().numpy()
            agent_data['positions'].append(position)
            velocity = img_obs[j, :, 3:6].squeeze().cpu().numpy()
            agent_data['velocities'].append(velocity)
            # quaternion = np.array([0,0,0,1])
            # agent_data['quaternions'].append(quaternion)
            agent_data['quaternions'].append(orientation.as_quat())

            # Read sun angle data
            sun_angle = img_obs[j, :, 10].squeeze().cpu().numpy()

            if sun_angle.size == 1:
                sun = np.array([np.cos(sun_angle), -np.sin(sun_angle), 0])
            elif len(sun_angle) == 3:
                sun = sun_angle
            agent_data['sun_vectors'].append(sun)

            # Read inspected point data
            bool_array = np.zeros(100)
            agent_data['bool_arrays'].append(bool_array)

            # Read RTA intervention data
            rta_toggle = 0
            agent_data['rta_toggles'].append(rta_toggle)

            # Read thrust control data
            thrust = img_actions[j, :, :].squeeze().cpu().numpy()
            agent_data['thrust_controls'].append(thrust)

            # Read moment control data
            moments = np.array([0.,0.,0.])
            agent_data['moment_controls'].append(moments)

            delta_v = np.sum(np.abs(thrust)) / mass * step_size
            last_delta_v = agent_data['delta_vs'][-1] if agent_data['delta_vs'] else 0
            agent_data['delta_vs'].append(delta_v + last_delta_v)

            # VFD Annotation Data
            actions = thrust
            if isinstance(img_rewards, dict):
                rewards_dict = {
                    # rew_comp: img_rewards[rew_comp][j, :, :] for rew_comp in img_rewards.keys()
                    rew_comp: img_rewards[rew_comp][j] for rew_comp in img_rewards.keys()
                }
                values_dict = {
                    # rew_comp: img_values[rew_comp][j, :, :] for rew_comp in img_values.keys()
                    rew_comp: img_values[rew_comp][j] for rew_comp in img_values.keys()
                }
            else:
                raise NotImplementedError

            agent_data["actions"].append(actions)
            agent_data["rewards"].append(rewards_dict)
            agent_data["values"].append(values_dict)

            num_points_inspected = img_obs[j, :, :][0, 6].item()
            agent_data["num_points_inspected"].append(num_points_inspected)

        # Convert lists into numpy arrays
        agent_data = {k:np.array(v) for k,v in agent_data.items()}
        data.append(agent_data)
        self.episode_data[0] = data

        return data

    def process_eval_data(self):
        # for idx in range(self.num_test_cases):
        self.get_episode_data()
        return self.episode_data

    def _collect_keep_outs(self) -> Dict[str, np.ndarray]:
        keep_outs = {}
        # Use the first platform as a intermediary for getting all the keep out locations
        # We do not use the initialized value from the simulator, in anticipation of moving keep outs
        sensors = self.episode_artifact.steps[0].platforms[0]['sensors']
        for sensor_name in sensors:
            if sensor_name.startswith('Sensor_KeepOut'):
                keep_out_name = sensor_name[sensor_name.index('_') + 1:]
                keep_outs[keep_out_name] = [
                    step.platforms[0]['sensors'][sensor_name]['measurement'].m
                    for step in self.episode_artifact.steps
                ]
        return {keep_out_name: np.array(pos) for keep_out_name, pos in keep_outs.items()}

    def _collect_rendezvous_regions(self):
        entities = self.episode_artifact.env_config['simulator_reset_parameters'][
            'additional_entities']
        rndv_regions = {}
        # Find the position + radius of all rendezvous regions
        entity_param = lambda e, param: f"simulator_reset.additional_entities.{e}.config.{param}"
        for entity_name, entity in entities.items():
            if entity.get('entity_class', '').endswith('RendezvousRegion'):
                if entity_param(entity_name, 'azimuth_angle') in self.episode_artifact.params and \
                    entity_param(entity_name, 'polar_angle') in self.episode_artifact.params:
                    # If rendezvous region is initialized with spherical coordinates, compute x,y,z,r
                    radius = self.episode_artifact.params[entity_param(entity_name, 'sphere_radius')].value
                    rho = self.episode_artifact.params[entity_param(entity_name, 'radius')].value
                    phi = self.episode_artifact.params[entity_param(entity_name, 'azimuth_angle')].value
                    theta = self.episode_artifact.params[entity_param(entity_name, 'polar_angle')].value
                    rndv_regions[entity_name] = {
                        'x': rho * np.sin(phi) * np.cos(theta),
                        'y': rho * np.sin(phi) * np.sin(theta),
                        'z': rho * np.cos(phi),
                        'radius': radius
                    }
                else:
                    # If rendezvous region is initialized with cartesian coordinates
                    rndv_regions[entity_name] = {
                        'x': self.episode_artifact.params[entity_param(entity_name, 'x')].value,
                        'y': self.episode_artifact.params[entity_param(entity_name, 'y')].value,
                        'z': self.episode_artifact.params[entity_param(entity_name, 'z')].value,
                        'radius': self.episode_artifact.params[entity_param(entity_name, 'radius')].value}
        return rndv_regions

    def draw_spacecraft(
        self,
        episode_idx: int = 0,
        platform_idx: int = 0,
        step: Optional[int] = None,
        scale: int = 5
    ) -> List[BaseTraceType]:
        """Draw a spacecraft, its trajectory, and sensor values at a given step.

        If no step is specified, will draw the last step in the episode.
        """
        episode_data = self.episode_data[episode_idx]
        # step = step if step is not None else self.episode_steps[episode_idx]
        step = step if step is not None else self.episode_steps[episode_idx]
        # platform_name = self.agent_configs[platform_idx]['name']
        platform_name = "deputy"
        trajectory = episode_data[platform_idx]['positions']
        traj_len = trajectory.shape[0]
        step = traj_len if step > traj_len else step
        pos = trajectory[step - 1]
        vel = episode_data[platform_idx]['velocities'][step - 1]
        quat = episode_data[platform_idx]['quaternions'][step - 1]
        rotation = Rotation.from_quat(quat)
        orientation = rotation.apply(np.array([1, 0, 0]))
        line_velocity = np.stack((pos, pos + scale * vel))
        assert line_velocity.shape == (2, 3)
        line_orient = np.stack((pos, pos + 200 * orientation))
        assert line_orient.shape == (2, 3)

        # Set multi-agent trajectory color palette
        traj_color_level = int(512*platform_idx/self.platform_count)
        g = traj_color_level if traj_color_level < 256 else 0
        traj_color = f'rgb({max(traj_color_level-256, 0)},{g},255)'

        traces = [
            # Position
            go.Scatter3d(
                x=[pos[0]],
                y=[pos[1]],
                z=[pos[2]],
                name=f'{platform_name}_Position',
                mode='markers',
                marker=dict(color='navy', size=4)
            ),
            # Trajectory
            go.Scatter3d(
                x=trajectory[:step, 0],
                y=trajectory[:step, 1],
                z=trajectory[:step, 2],
                name=f'{platform_name}_Trajectory',
                mode='lines',
                line=dict(color=traj_color, width=2),
                showlegend=False
            ),
            # Orientation
            go.Scatter3d(
                x=line_orient[:, 0],
                y=line_orient[:, 1],
                z=line_orient[:, 2],
                name=f'{platform_name}_Orientation',
                mode='lines',
                line=dict(color='orange', width=3)
            ),
            # # Velocity
            # go.Scatter3d(
            #     x=line_velocity[:, 0],
            #     y=line_velocity[:, 1],
            #     z=line_velocity[:, 2],
            #     name=f'{platform_name}_Velocity',
            #     mode='lines',
            #     line=dict(color='limegreen', width=3)
            # )
            ]

        # Geometry
        if self.agent_geometry:
            traces.append(
                *self._draw_sphere(
                    platform_name,
                    x=pos[0],
                    y=pos[1],
                    z=pos[2],
                    radius=5,
                    opacity=0.5,
                    colorscale='Blues'
                    ))

        if self.plot_rta:
            try:
                rta_pts = self.rta_intervening_points_cumulative[platform_idx][step]
                if len(rta_pts) > 0:
                    traces.append(
                    go.Scatter3d(
                    x=rta_pts[:, 0],
                    y=rta_pts[:, 1],
                    z=rta_pts[:, 2],
                    name='RTA Intervening',
                    mode='lines',
                    line=dict(color='red', width=3),
                    showlegend=False
                        ),
                    )
            except KeyError:
                pass

        return traces


    def draw_all_spacecrafts(
        self,
        episode_idx: int = 0,
        step: Optional[int] = None,
        scale: int = 5
    ) -> List[BaseTraceType]:
        """Draw all spacecrafts, its trajectory, and sensor values at a given step.

        If no step is specified, will draw the last step in the episode.
        """
        return [traces for platform_idx in range(self.platform_count)
                for traces in self.draw_spacecraft(episode_idx, platform_idx, step, scale)]

    def draw_rendezvous_markers(
        self,
        episode_idx: int = 0,
        platform_idx: int = 0,
        step: Optional[int] = None
        ) -> List[BaseTraceType]:
        # Rendezvous Success Marker
        episode_data = self.episode_data[episode_idx]
        # step = step if step is not None else len(self.episode_steps[episode_idx])
        step = step if step is not None else self.episode_steps[episode_idx]
        platform_name = self.agent_configs[platform_idx]['name']
        rendezvous_step = self.rendezvous_timesteps.get(platform_idx, -1)
        rendezvous_pos = episode_data[platform_idx]['position'][rendezvous_step, :]
        return [
            go.Scatter3d(
                x=[rendezvous_pos[0]],
                y=[rendezvous_pos[1]],
                z=[rendezvous_pos[2]],
                name=f'{platform_name}_complete',
                mode='markers',
                marker=dict(color='green', symbol='diamond', size=4, opacity=1),
                visible=True if rendezvous_step != -1 and rendezvous_step < step else False)
            ]

    def draw_collision_markers(
        self,
        episode_idx: int = 0,
        platform_idx: int = 0,
        step: Optional[int] = None
        ) -> List[BaseTraceType]:
        # Collision Marker
        episode_data = self.episode_data[episode_idx]
        # step = step if step is not None else len(self.episode_steps[episode_idx])
        step = step if step is not None else self.episode_steps[episode_idx]
        platform_name = self.agent_configs[platform_idx]['name']
        collision_step = self.collision_timesteps.get(platform_idx, -1)
        collision_pos = episode_data[platform_idx]['position'][collision_step, :]
        return [
            go.Scatter3d(
                x=[collision_pos[0]],
                y=[collision_pos[1]],
                z=[collision_pos[2]],
                name=f'{platform_name}_collision',
                mode='markers',
                marker=dict(color='red', symbol='diamond', size=5),
                visible=True if collision_step != -1 and collision_step < step else False)
            ]

    def draw_sun_angle(
        self,
        episode_idx: int = 0,
        step: Optional[int] = None,
        scale=50) -> List[BaseTraceType]:
        """Draw a vector in the Hill's reference frame pointing to the sun's position at a given step.

        If no step is specified, will draw the last step in the episode.
        """
        episode_data = self.episode_data[episode_idx]
        # step = step if step is not None else len(self.episode_steps[episode_idx])
        step = step if step is not None else self.episode_steps[episode_idx]
        sun_vec = episode_data[0]['sun_vectors'][step - 1]
        line_sun = np.stack((np.zeros(3), scale * sun_vec))

        return [
            go.Scatter3d(
                x=line_sun[:, 0],
                y=line_sun[:, 1],
                z=line_sun[:, 2],
                name='Sun Angle',
                mode='lines',
                line=dict(color='gold', width=10),
            ),
        ]

    @staticmethod
    def get_sphere_mesh(
        x: float,
        y: float,
        z: float,
        radius: float,
        resolution: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Produce (x,y,z) coordinates for a mesh grid wrapping a sphere at a given point."""
        theta, phi = np.mgrid[0:2 * np.pi:resolution * 2j, 0:np.pi:resolution * 1j]
        X = radius * np.cos(theta) * np.sin(phi) + x
        Y = radius * np.sin(theta) * np.sin(phi) + y
        Z = radius * np.cos(phi) + z
        return X, Y, Z

    def _draw_sphere(
        self,
        name: str,
        x: float = 0,
        y: float = 0,
        z: float = 0,
        radius: float = 10,
        opacity: float = 0.5,
        **kwargs
    ) -> List[BaseTraceType]:
        """Draw a spherical trace at a given location."""
        X, Y, Z = self.get_sphere_mesh(x, y, z, radius)
        colorscale = kwargs.get('colorscale')
        return [
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                opacity=opacity,
                name=name,
                colorscale=colorscale,
                showscale=False,
                surfacecolor=np.ones_like(X),
            )
        ]

    def draw_all_keepouts(self, step: Optional[int] = None) -> List[BaseTraceType]:
        """Draw traces to represent all keep out geometries"""
        step = step if step is not None else len(self.episode_artifact.steps)
        traces = []
        for keep_out_name, pos in self.keep_outs.items():
            traces.extend(
                self._draw_sphere(
                    keep_out_name,
                    x=pos[step-1, 0],
                    y=pos[step-1, 1],
                    z=pos[step-1, 2],
                    radius=pos[step-1, 3],
                    opacity=0.3,
                    colorscale='Reds'
                )
            )
        return traces

    def draw_all_rendezvous_regions(self) -> List[BaseTraceType]:
        """Aggregate traces that represent all the rendezvous regions in the episode."""
        traces = []
        for region_name, config in self.rndv_regions.items():
            traces.extend(
                self._draw_sphere(
                    region_name, colorscale='Greens', opacity=0.4, **config
                )
            )
        return traces

    def create_play_button(self, name: str, fps: int) -> Dict:
        """Define a button that plays the animation at a certain fps."""
        return dict(
            label=name,
            method='animate',
            args=[
                None, {
                    'frame': {
                        'duration': 1000 / fps,
                        'redraw': True
                    },
                    'fromcurrent': True,
                }
            ]
        )

    def create_slider(self, idx=0) -> Dict:
        """Define a slider control to scroll through time steps of the animation."""
        return dict(
            yanchor='top',
            xanchor='left',
            currentvalue=dict(
                font=dict(size=20), prefix='Time Step ', visible=True, xanchor='right'
            ),
            pad=dict(b=10, t=50),
            len=0.9,
            x=0.1,
            y=0,
            steps=[
                dict(
                    args=[
                        [f'episode{idx}_step{step}'],
                        dict(
                            frame=dict(duration=50, redraw=True),
                            mode='immediate',
                            transition=dict(duration=0)
                        )
                    ],
                    label=step,
                    method='animate'
                ) for step in range(1, self.episode_steps[idx] + 1)
            ]
        )

    def get_layout(self, step_num=0, **kwargs) -> go.Layout:
        """Define the layout for the animation."""
        xm, xM = kwargs.pop('xm',
                            -self.MAX_DISTANCE), kwargs.pop('xM', self.MAX_DISTANCE)
        ym, yM = kwargs.pop('ym',
                            -self.MAX_DISTANCE), kwargs.pop('yM', self.MAX_DISTANCE)
        zm, zM = kwargs.pop('zm',
                            -self.MAX_DISTANCE), kwargs.pop('zM', self.MAX_DISTANCE)
        episode_idx = kwargs.pop('idx', self.episode_idx)

        # Collect data
        actions = self.episode_data[0][0]["actions"]
        rewards = self.episode_data[0][0]["rewards"]
        values = self.episode_data[0][0]["values"]
        num_points_inspected = self.episode_data[0][0]["num_points_inspected"]

        # Initialize position and color cycle
        color_cycle = ['red', 'green', 'blue', 'orange', 'purple']
        color_iter = itertools.cycle(color_cycle)

        # Add annotations
        # for i in range(len(actions)):
        y_pos = 0.95  # Start at the top of the annotation panel

        y_pos, action_annotations = self.get_annotation(actions[step_num], y_pos, color_iter, "ACTIONS")
        y_pos, reward_annotations = self.get_annotation(rewards[step_num], y_pos, color_iter, "REWARDS")
        y_pos, value_annotations = self.get_annotation(values[step_num], y_pos, color_iter, "VALUES")
        y_pos, num_points_annotations = self.get_annotation(num_points_inspected[step_num], y_pos, color_iter, "INSPECTED POINTS")
        annotations = num_points_annotations + action_annotations + reward_annotations + value_annotations

        return go.Layout(
            # 3D Scene Layout
            scene=go.layout.Scene(
                xaxis=dict(range=[xm, xM], autorange=False, zeroline=False),
                yaxis=dict(range=[ym, yM], autorange=False, zeroline=False),
                zaxis=dict(range=[zm, zM], autorange=False, zeroline=False),
                aspectmode='cube'
            ),
            title_text=self.title_text,
            hovermode='closest',
            annotations=annotations,
            # Buttons
            updatemenus=[
                dict(
                    type='buttons',
                    direction='left',
                    pad=dict(b=10, t=50),
                    x=0.1,
                    y=0,
                    xanchor='right',
                    yanchor='top',
                    showactive=False,
                    buttons=[
                        # Play and Pause buttons
                        self.create_play_button('Play', 15),
                        self.create_play_button('Slideshow', 2),
                        dict(
                            label='Pause',
                            method='animate',
                            args=[
                                [None], {
                                    'frame': {
                                        'duration': 0,
                                        'redraw': False
                                        },
                                    'mode': 'immediate',
                                    'transition': {
                                        'duration': 0
                                        }
                                    }
                                ]
                            ),
                        ]
                    ),
                # Episode Selection Dropdown Menu
                go.layout.Updatemenu(
                    active=self.episodes_to_plot.index(episode_idx),
                    buttons=[
                            dict(
                                label = f'episode{button_idx}',
                                method = 'animate',
                                args=[[f'episode{button_idx}_step{self.episode_steps[button_idx]}'],
                                        dict(
                                            frame=dict(duration=50, redraw=True),
                                            mode='immediate',
                                            transition=dict(duration=0)
                                            )
                                      ]
                                )
                                for button_idx in self.episodes_to_plot
                        ]
                    )
                ],
            sliders=[self.create_slider(episode_idx)]
        )

    @abc.abstractmethod
    def make_frames(self) -> List[go.Frame]:
        """Generate all frames for the animation."""
        return NotImplemented

    @abc.abstractmethod
    def make_figure(self) -> go.Figure:
        """Assemble the Plotly Figure to be displayed."""
        return NotImplemented

    def make_figure_by_episode_idx(self, idx=0):
        """Make plotly figure for a specific episode"""
        #self.set_episode_artifact_index(idx)
        if idx not in self.episode_data:
            self.get_episode_data(idx)
        if idx not in self.figures:
            fig = self.make_figure()
            self.figures[idx] = fig
        return self.figures[idx]

    def make_episode_figures(self):
        """Returns a list of Plotly Figures for each episode"""
        figures = []
        for idx in self.episodes_to_plot:
            figures.append(self.make_figure_by_episode_idx(idx))

        return figures

    def make_multi_episode_figure(self, episode_count=None):
        """Assemble a multi-episode Plotly Figure"""
        print("Generating frames for multi-agent multi-episode figure...")
        episode_count = int(episode_count) if episode_count else None
        # if self.num_test_cases != len(self.episode_data):
        self.process_eval_data()
        # episodes_idxs = self.get_episode_idxs_to_plot(episode_count)
        episodes_idxs = [0]
        self.episodes_to_plot = episodes_idxs
        frames = []
        for idx in episodes_idxs:
            #self.set_episode_artifact_index(idx)
            frames += self.make_frames(idx)

        initial_frame = self.episode_steps[0] - 1
        fig = go.Figure(
            data=frames[initial_frame].data,
            layout=frames[initial_frame].layout,
            frames=frames
        )
        self.multi_episode_figure = fig
        return self.multi_episode_figure

    def make_episode_html_figures(self):
        """Returns a list of HTML rendered Plotly Figures for each episode"""
        figure_htmls = []
        for idx in self.episodes_to_plot:
            figure = self.make_figure_by_episode_idx(idx)
            figure_htmls.append(figure.to_html(
                config={},
                auto_play=False,
                include_plotlyjs=True,
                include_mathjax="cdn",
                full_html=True,
                default_width="100%",
                default_height="100%",
                validate=True))

        return figure_htmls

    def write_image_sequence(self, episode_idx=0):
        """Convert animated plotly figure to an image sequence."""
        fig = self.make_figure_by_episode_idx(episode_idx)
        (self.save_dir / 'figs').mkdir(parents=True, exist_ok=True)

        for i, frame in enumerate(fig.frames):
            frame_fig = go.Figure(frame.data, fig.layout)
            frame_fig.write_image(file=self.save_dir / f'figs/figure{i}.png', width=1280, height=720)

    def write_video_by_episode_idx(self, episode_idx=0, fps=5, file_name: str = ""):
        """Convert animated plotly figure to a mp4 video."""
        fig = self.make_figure_by_episode_idx(episode_idx)

        output_file = self.save_dir / f'videos/{file_name}episode{episode_idx}.mp4'
        output_file.parent.mkdir(parents=True, exist_ok=True)

        writer = imageio.get_writer(output_file, fps=fps)
        for i, frame in enumerate(fig.frames):
            # frame_fig = go.Figure(frame.data, fig.layout)
            frame_fig = go.Figure(frame.data, frame.layout)
            img_data = frame_fig.to_image(format='png', width=1280, height=720)
            image = imageio.imread(img_data, format='PNG')
            writer.append_data(image)

        writer.close()
        print("Video saved at:", output_file)

    def write_video(self, file_name: str):
        """Save animated plotly episodes as mp4 videos"""
        print("Generating videos for episodes. This might take a while...")
        for idx in self.episodes_to_plot:
            self.write_video_by_episode_idx(episode_idx=idx, file_name=file_name)

    def make_multi_episode_metrics_plots(self):
        """Make multiepisode metrics plot for multi-agent rendezvous"""
        figs = []
        for idx in self.episodes_to_plot:
            #self.set_episode_artifact_index(idx)
            fig = self.make_metrics_plots(idx)
            fig.update_traces(dict(meta=f"Episode{idx}", visible=False))
            figs.append(fig)

        main_fig = figs[0]
        main_fig.update_traces(patch=dict(visible=True))
        main_fig.add_traces([trace for fig in figs[1:] for trace in fig.data])
        main_fig.update_layout(
            updatemenus=[
                dict(
                    active=0,
                    buttons=list([
                        dict(label=f"Episode{idx}",
                            method="update",
                            args=[{"visible": [data.meta == f"Episode{idx}" for data in main_fig.data]}])
                        for idx in self.episodes_to_plot
                    ]),
                )
            ])
        return main_fig


class ThreeDOFInspectionFigure(PlotlyFigure):
    """Plotly figure for visualizing checkpoints on the 6-DOF inspection task."""
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.multi_episode_figure = None
        self.inspection_markers = True
        self.collision_markers = True

    @property
    def title_text(self) -> str:
        """Title for the episode visualization figure."""
        return "6-DoF Inspection V2 Task"

    def draw_chief(self, episode_idx=0, step=0) -> List[BaseTraceType]:
        """Draw key points that make up the chief."""
        episode_data = self.episode_data[episode_idx]
        bool_arrays = [x['bool_arrays'] for x in episode_data]
        max_length = max(len(arr) for arr in bool_arrays)
        padded_arrays = []
        for arr in bool_arrays:
            new_array = np.zeros((max_length, arr.shape[1]))
            new_array[:arr.shape[0], :arr.shape[1]] = arr
            padded_arrays.append(new_array)
        padded_arrays = np.array(padded_arrays)
        #padded_arrays = np.array([np.pad(arr, ((0, max_length - len(arr))), constant_values=np.zeros(100)) for arr in bool_arrays])
        bool_array = np.any(padded_arrays[:,step-1,:], axis=0)
        sun = episode_data[0]['sun_vectors'][step-1]
        colors = ['green' if x else 'red' for x in bool_array]
        colors = np.array(colors)

        traces = []

        dummy_chief = CWHSpacecraft(
            name='chief',
            position=np.array([0.,0.,0.]),
            velocity=np.array([0.,0.,0.]),
        )
        dummy_priority_vector = np.array([1.,0.,0.])
        points_map = {
            "chief": InspectionPointSet(name='chief', parent=dummy_chief, num_points=100, radius=1, priority_vector=dummy_priority_vector)
        }
        for entity, config in points_map.items():
            num_points = 100
            radius = 1
            points_algorithm = 'cmu'

            sphere = points_map['chief']._points
            # sphere = InspectionPointSet._generate_points(num_points, points_algorithm=points_algorithm)
            # if points_algorithm == "cmu":
            #     sphere = InspectionPointSet.points_on_sphere_cmu(InspectionPointSet, num_points, radius)
            # elif points_algorithm == "fibonacci":
            #     sphere = InspectionPointSet.points_on_sphere_fibonacci(InspectionPointSet, num_points, radius)
            # else:
            #     raise ValueError(
            #         f"Unknown points algorithm for {entity}: {points_algorithm}"
            #     )

            list_of_arrays = [sphere[i].position for i, point in sphere.items()]
            points = np.vstack(list_of_arrays)


            # sphere = np.asarray(list(sphere.values()))
            points_t = points.T
            # for i, point in enumerate(points):
            #     points[i] = point.position
            assert points_t.shape[0] == 3
            shades = np.sum(sun * points, axis=1)
            shades[shades < 0] = 0
            shades = shades * 255 / np.max(shades)
            shades = np.tile(shades, (3,1))
            #colors = [shades for c in shades]
            traces.append(go.Scatter3d(
                    x=points_t[0],
                    y=points_t[1],
                    z=points_t[2],
                    name='Key Points',
                    mode='markers',
                    marker=dict(color=colors, size=4),
                ))
        return traces

    def get_layout(self, step_num=0, **kwargs) -> go.Layout:
        """Define the layout for the animation."""
        xm, xM = kwargs.pop('xm',
                            -self.MAX_DISTANCE), kwargs.pop('xM', self.MAX_DISTANCE)
        ym, yM = kwargs.pop('ym',
                            -self.MAX_DISTANCE), kwargs.pop('yM', self.MAX_DISTANCE)
        zm, zM = kwargs.pop('zm',
                            -self.MAX_DISTANCE), kwargs.pop('zM', self.MAX_DISTANCE)
        episode_idx = kwargs.pop('idx', self.episode_idx)

        # Collect data
        actions = self.episode_data[0][0]["actions"]
        rewards = self.episode_data[0][0]["rewards"]
        values = self.episode_data[0][0]["values"]
        num_points_inspected = self.episode_data[0][0]["num_points_inspected"]

        # Initialize position and color cycle
        color_cycle = ['red', 'green', 'blue', 'orange', 'purple']
        color_iter = itertools.cycle(color_cycle)

        # Add annotations
        # for i in range(len(actions)):
        y_pos = 0.95  # Start at the top of the annotation panel

        y_pos, action_annotations = self.get_annotation(actions[step_num-1], y_pos, color_iter, "ACTIONS")
        y_pos, reward_annotations = self.get_annotation(rewards[step_num-1], y_pos, color_iter, "REWARDS")
        y_pos, value_annotations = self.get_annotation(values[step_num-1], y_pos, color_iter, "VALUES")
        y_pos, num_points_annotations = self.get_annotation(num_points_inspected[step_num-1], y_pos, color_iter, "INSPECTED POINTS")
        annotations = num_points_annotations + action_annotations + reward_annotations + value_annotations

        return go.Layout(
            # 3D Scene Layout
            scene=go.layout.Scene(
                xaxis=dict(range=[xm, xM], autorange=False, zeroline=False),
                yaxis=dict(range=[ym, yM], autorange=False, zeroline=False),
                zaxis=dict(range=[zm, zM], autorange=False, zeroline=False),
                aspectmode='cube'
            ),
            title_text=self.title_text,
            hovermode='closest',
            annotations=annotations,
            # Buttons
            updatemenus=[
                dict(
                    type='buttons',
                    direction='left',
                    pad=dict(b=10, t=50),
                    x=0.1,
                    y=0,
                    xanchor='right',
                    yanchor='top',
                    showactive=False,
                    buttons=[
                        # Play and Pause buttons
                        self.create_play_button('Play', 15),
                        self.create_play_button('Slideshow', 2),
                        dict(
                            label='Pause',
                            method='animate',
                            args=[
                                [None], {
                                    'frame': {
                                        'duration': 0,
                                        # 'redraw': False
                                        'redraw': True
                                        },
                                    'mode': 'immediate',
                                    'transition': {
                                        'duration': 0
                                        }
                                    }
                                ]
                            ),
                        ]
                    ),
                # Episode Selection Dropdown Menu
                go.layout.Updatemenu(
                    active=self.episodes_to_plot.index(episode_idx),
                    buttons=[
                            dict(
                                label = f'episode{button_idx}',
                                method = 'animate',
                                args=[[f'episode{button_idx}_step{self.episode_steps[button_idx]}'],
                                        dict(
                                            frame=dict(duration=50, redraw=True),
                                            mode='immediate',
                                            transition=dict(duration=0)
                                            )
                                      ]
                                )
                                for button_idx in self.episodes_to_plot
                        ]
                    )
                ],
            sliders=[self.create_slider(episode_idx)]
        )

    def make_frames(self, episode_idx=0, **kwargs) -> List[go.Frame]:
        """Generate all frames for the animation."""
        return [
            go.Frame(
                name=f'episode{episode_idx}_step{step_num}',
                data=[
                    *self.draw_all_spacecrafts(episode_idx, step_num),
                    *self.draw_chief(episode_idx, step_num),
                    *self.draw_sun_angle(episode_idx, step_num)
                ],
                layout=self.get_layout(idx=episode_idx, step_num=step_num),
                # redraw=True,
                **kwargs,
                # {'name': f'episode{episode_idx}_step{step_num}', 'redraw': True}
            ) for step_num in range(1, self.episode_steps[episode_idx] + 1)
        ]

    def make_figure(self, episode_idx=0) -> go.Figure:
        """Assemble the Plotly Figure to be displayed."""
        frames = self.make_frames(episode_idx)
        fig = go.Figure(
            data=[
                *self.draw_all_spacecrafts(episode_idx),
                *self.draw_chief(),
                *self.draw_sun_angle(episode_idx),
            ],
            layout=self.get_layout(),
            frames=frames
        )
        return fig

    def make_metrics_plots(self, episode_idx=0) -> go.Figure:
        """Assemble the Plotly Figure to be displayed."""
        agent_names = [agent['name'] for agent in self.agent_configs]
        if self.num_test_cases != len(self.episode_data):
            data = self.process_eval_data()[episode_idx]
        else:
            data = self.episode_data[episode_idx]
        fig = make_subplots(rows=5, row_heights=[0.2]*5, cols=self.platform_count,
                            column_titles=agent_names)
        fig.update_layout(title=f"{self.title_text} Episode Metrics")
        for platform_idx in range(self.platform_count):
            n_steps = list(range(self.episode_steps[episode_idx]))
            column = platform_idx + 1
            # Inspected Points
            inspected_points = np.sum(data[platform_idx]['bool_arrays'], axis=1)
            fig.add_traces([
                go.Scatter(x=n_steps, y=inspected_points, line=dict(color='blue', width=1), showlegend=False)
            ], rows=1, cols=column)
            # Relative Speed
            vels = data[platform_idx]['velocities']
            fig.add_traces([
                go.Scatter(x=n_steps, y=np.linalg.norm(vels, axis=1), line=dict(color='blue', width=1), showlegend=False)
            ], rows=2, cols=column)
            # Thrust controls applied
            thrust_controls = data[platform_idx]['thrust_controls']
            fig.add_traces([
                go.Scatter(x=n_steps, y=thrust_controls[:,0], name='Fx', mode='lines', line=dict(color='red', width=1), legendgroup='3'),
                go.Scatter(x=n_steps, y=thrust_controls[:,1], name='Fy', mode='lines', line=dict(color='green', width=1), legendgroup='3'),
                go.Scatter(x=n_steps, y=thrust_controls[:,2], name='Fz', mode='lines', line=dict(color='blue', width=1), legendgroup='3'),
            ], rows=3, cols=column)
            # Moment controls applied
            moment_controls = data[platform_idx]['moment_controls']
            fig.add_traces([
                go.Scatter(x=n_steps, y=moment_controls[:,0], name='mx', mode='lines', line=dict(color='orange', width=1), legendgroup='4'),
                go.Scatter(x=n_steps, y=moment_controls[:,1], name='my', mode='lines', line=dict(color='yellow', width=1), legendgroup='4'),
                go.Scatter(x=n_steps, y=moment_controls[:,2], name='mz', mode='lines', line=dict(color='purple', width=1), legendgroup='4'),
            ], rows=4, cols=column)
            # Plot delta-v usage across the episode
            delta_vs = data[platform_idx]['delta_vs']
            fig.add_traces([
                go.Scatter(x=n_steps, y=delta_vs, mode='lines', line=dict(color='blue', width=1), showlegend=False),
            ], rows=5, cols=column)

            max_speed = np.max(np.linalg.norm(vels, axis=1))
            max_delta_v = delta_vs[-1] + 0.5
            num_points = self.env_config['simulator']['config']['inspection_points_map']['chief']['num_points']

            fig.update_xaxes(patch=dict(title='Time [sec]'), row=1, col=column)
            fig.update_yaxes(patch=dict(title='Inspected Points', range=[0, num_points]), row=1, col=column)
            fig.update_xaxes(patch=dict(title='Time [sec]'), row=2, col=column)
            fig.update_yaxes(patch=dict(title='Relative Speed [m/s]', range=[-max_speed * 0.01, max_speed * 1.05]), row=2, col=column)
            fig.update_yaxes(patch=dict(title='Time [sec]'), row=3, col=column)
            fig.update_yaxes(patch=dict(title='Thrust Controls [N]', range=[-1.05, 1.05]), row=3, col=column)
            fig.update_yaxes(patch=dict(title='Time [sec]'), row=4, col=column)
            fig.update_yaxes(patch=dict(title='Moment Controls [Nm]', range=[-0.0105, 0.0105]), row=4, col=column)
            fig.update_yaxes(patch=dict(title='Time [sec]'), row=5, col=column)
            fig.update_yaxes(patch=dict(title='Delta V [m/s]', range=[0, max_delta_v * 1.05]), row=5, col=column)

        return fig

    # Function to add annotations to each frame
    def get_annotation(self, data_list, y_pos, color_iter, label):
        annotations = []
        x_pos = 0.9

        # Label
        annotations.append(
            dict(
                x=x_pos,
                y=y_pos,
                xref="paper",
                yref="paper",
                text=f"{label}",
                showarrow=False,
                font=dict(size=9, color="black")
            )
        )
        y_pos -= 0.025

        # if data_list:
        if isinstance(data_list, dict):
            for key, value in data_list.items():
                # Check if value is an array and format appropriately
                # if isinstance(value, np.ndarray) and value.size == 1:
                value = value.item()  # Convert single-value array/tensor to scalar

                color = next(color_iter)
                annotations.append(
                    dict(
                        x=x_pos,
                        y=y_pos,
                        xref="paper",
                        yref="paper",
                        text=f"{key}: {value:.2f}",
                        showarrow=False,
                        font=dict(size=9, color=color)
                    )
                )
                y_pos -= 0.025

        elif isinstance(data_list, np.ndarray):
            color = next(color_iter)
            annotations.append(
                dict(
                    x=x_pos,
                    y=y_pos,
                    xref="paper",
                    yref="paper",
                    text=f"{str(data_list)}",
                    showarrow=False,
                    font=dict(size=9, color=color)
                )
            )
            y_pos -= 0.025

        else:
            color = next(color_iter)
            annotations.append(
                dict(
                    x=x_pos,
                    y=y_pos,
                    xref="paper",
                    yref="paper",
                    text=f"{str(data_list.item())}",
                    showarrow=False,
                    font=dict(size=9, color=color)
                )
            )
            y_pos -= 0.025

        return y_pos, annotations

    def make_multi_episode_figure(self, episode_count=None):
        """Assemble a multi-episode Plotly Figure"""
        print("Generating frames for multi-agent multi-episode figure...")
        episode_count = int(episode_count) if episode_count else None
        self.process_eval_data()
        episodes_idxs = [0]
        self.episodes_to_plot = episodes_idxs
        frames = []
        for idx in episodes_idxs:
            frames += self.make_frames(idx)

        # Add VFD annotations

        # # Collect data
        # actions = self.episode_data[0][0]["actions"]
        # rewards = self.episode_data[0][0]["rewards"]
        # values = self.episode_data[0][0]["values"]
        # num_points_inspected = self.episode_data[0][0]["num_points_inspected"]

        # # Initialize position and color cycle
        # color_cycle = ['red', 'green', 'blue', 'orange', 'purple']
        # color_iter = itertools.cycle(color_cycle)

        # # Add annotations
        # for i in range(len(actions)):
        #     y_pos = 0.95  # Start at the top of the annotation panel

        #     y_pos, action_annotations = self.get_annotation(actions[i], y_pos, color_iter, "ACTIONS")
        #     y_pos, reward_annotations = self.get_annotation(rewards[i], y_pos, color_iter, "REWARDS")
        #     y_pos, value_annotations = self.get_annotation(values[i], y_pos, color_iter, "VALUES")
        #     y_pos, num_points_annotations = self.get_annotation(num_points_inspected[i], y_pos, color_iter, "INSPECTED POINTS")
        #     annotations = num_points_annotations + action_annotations + reward_annotations + value_annotations
        #     frames[i]["layout"]["annotations"] = annotations

        #     # Log VFD
        #     with open("vfd.txt", "a") as file:
        #         file.write(f"Step: {i}\n")
        #         file.write(f"Actions: {actions[i]}\n")
        #         for k,v in rewards[i].items():
        #             file.write(f"{k} Reward: {v}\n")
        #         for k,v in values[i].items():
        #             file.write(f"{k} Value: {v}\n")
        #         file.write(f"Inspected Points: {num_points_inspected[i]}\n")
        #         file.write(f"\n\n")


        initial_frame = self.episode_steps[0] - 1
        fig = go.Figure(
            data=frames[initial_frame].data,
            layout=frames[0].layout,
            frames=frames
        )
        self.multi_episode_figure = fig
        return self.multi_episode_figure


class SixDOFRendezvousFigure(PlotlyFigure):
    """Plotly figure for visualizing checkpoints on the 6-DOF rendezvous task."""
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.multi_episode_figure = None
        self.figure = None
        self.rendezvous_markers = True
        self.collision_markers = True

    @property
    def title_text(self) -> str:
        """Title for the episode visualization figure."""
        return "6-DoF Rendezvous Task"

    def make_frames(self, episode_idx=0, **kwargs) -> List[go.Frame]:
        """Generate all frames for the animation."""
        return [
            go.Frame(
                name=f'episode{episode_idx}_step{step_num}',
                data=[
                    *self.draw_all_spacecrafts(episode_idx, step_num),
                    *self.draw_all_rendezvous_regions(episode_idx),
                    *self.draw_all_keepouts(episode_idx, step_num)
                ],
                layout=self.get_layout(idx=episode_idx),
                **kwargs
            ) for step_num in range(1, self.episode_steps[episode_idx] + 1)
        ]

    def make_figure(self):
        """Assemble the Plotly Figure to be displayed."""
        frames = self.make_frames()
        fig = go.Figure(
            data=[
                *self.draw_all_spacecrafts(),
                *self.draw_all_rendezvous_regions(),
                *self.draw_all_keepouts()
            ],
            layout=self.get_layout(),
            frames=frames
        )
        return fig

    def make_metrics_plots(self) -> go.Figure:
        """Assemble the Plotly Figure to be displayed."""
        fig = make_subplots(rows=5, row_heights=[0.2]*5, cols=self.platform_count,
                            column_titles=list(self.episode_artifact.agent_to_platforms.keys()))
        fig.update_layout(title=f"{self.title_text} Episode Metrics")
        for platform_idx in range(self.platform_count):
            # Calculate episode metrics
            controls = {
                'Fx': [],
                'Fy': [],
                'Fz': [],
                'mx': [],
                'my': [],
                'mz': []
            }
            vels = []
            dists = []
            for step in self.episode_artifact.steps:
                platform = step.platforms[platform_idx]
                controllers = platform['controllers']
                controls['Fx'].append(controllers['X Thrust']['applied_controls'].m.item())
                controls['Fy'].append(controllers['Y Thrust']['applied_controls'].m.item())
                controls['Fz'].append(controllers['Z Thrust']['applied_controls'].m.item())
                controls['mx'].append(controllers['X Moment']['applied_controls'].m.item())
                controls['my'].append(controllers['Y Moment']['applied_controls'].m.item())
                controls['mz'].append(controllers['Z Moment']['applied_controls'].m.item())

                vels.append(platform['velocity'])
                dists.append(platform['position'] - platform['sensors']['Sensor_Rendezvous_Position']['measurement'].m)
            n_steps = list(range(len(self.episode_artifact.steps)))
            column = platform_idx + 1
            # Distance from rendezvous region
            fig.add_traces([
                go.Scatter(x=n_steps, y=np.linalg.norm(dists, axis=1), line=dict(color='blue', width=1), showlegend=False)
            ], rows=1, cols=column)
            # Relative Speed
            fig.add_traces([
                go.Scatter(x=n_steps, y=np.linalg.norm(vels, axis=1), line=dict(color='blue', width=1), showlegend=False)
            ], rows=2, cols=column)
            # Thrust controls applied
            fig.add_traces([
                go.Scatter(x=n_steps, y=controls['Fx'], name='Fx', mode='lines', line=dict(color='red', width=1), legendgroup='3'),
                go.Scatter(x=n_steps, y=controls['Fy'], name='Fy', mode='lines', line=dict(color='green', width=1), legendgroup='3'),
                go.Scatter(x=n_steps, y=controls['Fz'], name='Fz', mode='lines', line=dict(color='blue', width=1), legendgroup='3'),
            ], rows=3, cols=column)
            # Moment controls applied
            fig.add_traces([
                go.Scatter(x=n_steps, y=controls['mx'], name='mx', mode='lines', line=dict(color='orange', width=1), legendgroup='4'),
                go.Scatter(x=n_steps, y=controls['my'], name='my', mode='lines', line=dict(color='yellow', width=1), legendgroup='4'),
                go.Scatter(x=n_steps, y=controls['mz'], name='mz', mode='lines', line=dict(color='purple', width=1), legendgroup='4'),
            ], rows=4, cols=column)
            # Plot delta-v usage across the episode
            agent_name = self.episode_artifact.platform_to_agents[platform['name']][0]
            ref_store = self.episode_artifact.env_config['agents'][agent_name].class_config.config['reference_store']
            mass = ref_store['mass']
            step_size = ref_store['step_size']
            delta_vs = []
            delta_v_total = 0
            for Fx, Fy, Fz in zip(controls['Fx'], controls['Fy'], controls['Fz']):
                delta_v_total += np.sum(np.abs([Fx, Fy, Fz])) / mass * step_size
                delta_vs.append(delta_v_total)
            fig.add_traces([
                go.Scatter(x=n_steps, y=delta_vs, mode='lines', line=dict(color='blue', width=1), showlegend=False),
            ], rows=5, cols=column)

            max_speed = np.max(np.linalg.norm(vels, axis=1))
            max_dist = np.max(np.linalg.norm(dists, axis=1))
            max_delta_v = delta_vs[-1] + 0.5

            fig.update_xaxes(patch=dict(title='Time [sec]'), row=1, col=column)
            fig.update_yaxes(patch=dict(title='Distance from Rendezvous [m]', range=[-max_dist * 0.01, max_dist * 1.05]), row=1, col=column)
            fig.update_xaxes(patch=dict(title='Time [sec]'), row=2, col=column)
            fig.update_yaxes(patch=dict(title='Relative Speed [m/s]', range=[-max_speed * 0.01, max_speed * 1.05]), row=2, col=column)
            fig.update_yaxes(patch=dict(title='Time [sec]'), row=3, col=column)
            fig.update_yaxes(patch=dict(title='Thrust Controls [N]', range=[-1.05, 1.05]), row=3, col=column)
            fig.update_yaxes(patch=dict(title='Time [sec]'), row=4, col=column)
            fig.update_yaxes(patch=dict(title='Moment Controls [Nm]', range=[-0.00105, 0.00105]), row=4, col=column)
            fig.update_yaxes(patch=dict(title='Time [sec]'), row=5, col=column)
            fig.update_yaxes(patch=dict(title='Delta V [m/s]', range=[0, max_delta_v * 1.05]), row=5, col=column)

        return fig
