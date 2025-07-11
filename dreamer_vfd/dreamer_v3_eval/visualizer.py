import matplotlib.pyplot as plt
from matplotlib import animation
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import (
    VIEWPORT_W,
    VIEWPORT_H,
    SCALE,
    LEG_DOWN,
    FPS,
    LEG_AWAY,
)
from Box2D import b2Vec2
import pickle
import itertools
import numpy as np
import torch
import copy
from pathlib import Path
from dreamer_vfd.dreamer_v3_eval.inspection_visualization_util import ThreeDOFInspectionFigure

# TODO: convert to correct env
import mo_gymnasium


class Visualizer:
    def visualize(
        self,
        imagined_observations,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        **kwargs,
    ):
        raise NotImplementedError("Subclasses must implement the `visualize` method")


class LunarLanderVisualizer(Visualizer):
    def __init__(self):
        self.env = gym.make("LunarLander-v2", render_mode="rgb_array")
        self.env.reset()
        self.env2 = gym.make("LunarLander-v2", render_mode="rgb_array")
        # self.env2 = copy.deepcopy(self.env) # issues with box2d being copied
        self.env2.reset()

    def save_frames_as_gif(
        self,
        img_frames,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        frames=None,
        actions=None,
        rewards=None,
        values=None,
        path="./",
        filename="gym_animation.gif",
    ):

        # Create a figure with two subplots: one for the image and one for the annotations
        plot_actual_trajectory = (
            frames is not None
            and actions is not None
            and rewards is not None
            and values is not None
        )
        num_columns = 2 if plot_actual_trajectory else 1
        size = [6.4, 7.2] if plot_actual_trajectory else [6.4, 4.8]
        fig, axes = plt.subplots(
            num_columns, 2, gridspec_kw={"width_ratios": [3, 1]}, figsize=size
        )
        if plot_actual_trajectory:
            ((ax_img, ax_annot), (real_ax_img, real_ax_annot)) = axes
            ax_img.set_title("Imagined Trajectory")
            real_ax_img.set_title("Actual Trajectory")
        else:
            (ax_img, ax_annot) = axes
            ax_img.set_title("Imagined Trajectory")

        # Setup the image subplot
        ax_img.imshow(img_frames[0])
        # ax_img.axis('off')  # Turn off axis

        # Setup the annotation subplot
        ax_annot.axis("off")  # Turn off axis
        ax_annot.set_xlim(0, 1)
        ax_annot.set_ylim(0, 1)

        def annotate_frame(i, axis, actions, rewards, values):
            # Define a list of colors to cycle through
            colors = [
                "red",
                "green",
                "blue",
                "cyan",
                "magenta",
                "gold",
                "orange",
                "purple",
                "brown",
                "crimson",
                "lime",
                "navy",
            ]
            color_cycle = itertools.cycle(colors)

            # Clear previous annotations
            axis.clear()
            axis.axis("off")

            # Function to add annotations in the annotation panel
            def add_annotation(data_list, y_pos, color_iter, label):
                # Label section of text
                axis.text(0.1, y_pos, f"{label}", fontsize=9, color="black")
                y_pos -= 0.075

                if i < len(data_list):
                    for key, value in data_list[i].items():
                        # Check if value is an array and format appropriately
                        if isinstance(value, np.ndarray) and value.size == 1:
                            value = value.item()  # Convert single-value array to scalar
                        color = next(color_iter)
                        axis.text(
                            0.1, y_pos, f"{key}: {value:.2f}", fontsize=9, color=color
                        )
                        y_pos -= 0.075
                return y_pos

            y_pos = 0.95  # Start at the top of the annotation panel
            color_iter = itertools.cycle(
                color_cycle
            )  # Reset color iterator for each frame
            y_pos = add_annotation(actions, y_pos, color_iter, "ACTIONS")
            y_pos = add_annotation(rewards, y_pos, color_iter, "REWARDS")
            add_annotation(values, y_pos, color_iter, "VALUES")

        def animate(i):
            ax_img.imshow(img_frames[i])
            annotate_frame(
                i, ax_annot, imagined_actions, imagined_rewards, imagined_values
            )
            if plot_actual_trajectory:
                real_ax_img.imshow(frames[i])
                annotate_frame(i, real_ax_annot, actions, rewards, values)

        anim = animation.FuncAnimation(
            fig, animate, frames=len(img_frames), interval=50
        )
        anim.save(path + filename, writer="imagemagick", fps=1)
        plt.close(fig)

    def update_env_state(self, env, observations):
        x_pos = float(
            (observations[0] * (VIEWPORT_W / SCALE / 2)) + (VIEWPORT_W / SCALE / 2)
        )
        y_pos = float(
            (observations[1] * (VIEWPORT_H / SCALE / 2))
            + (env.unwrapped.helipad_y + LEG_DOWN / SCALE)
        )
        x_vel = float((observations[2] * FPS) / (VIEWPORT_W / SCALE / 2))
        y_vel = float((observations[3] * FPS) / (VIEWPORT_H / SCALE / 2))
        angle = float(observations[4])
        angular_vel = float((observations[5] * FPS) / 20.0)

        env.unwrapped.lander.position = b2Vec2(x_pos, y_pos)
        env.unwrapped.lander.linearVelcoity = b2Vec2(x_vel, y_vel)
        env.unwrapped.lander.angle = angle
        env.unwrapped.lander.angularVelocity = angular_vel

        # right leg
        right_leg_x_pos = x_pos - (LEG_AWAY / SCALE)
        env.unwrapped.legs[0].position = b2Vec2(right_leg_x_pos, y_pos)
        env.unwrapped.legs[0].angle = angle - 0.05
        # left leg
        left_leg_x_pos = x_pos + (LEG_AWAY / SCALE)
        env.unwrapped.legs[1].position = b2Vec2(left_leg_x_pos, y_pos)
        env.unwrapped.legs[1].angle = angle + 0.05

    def visualize(
        self,
        imagined_observations,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        observations=None,
        actions=None,
        rewards=None,
        values=None,
        **kwargs,
    ):

        img_frames = []
        img_actions = []
        img_rewards = []
        img_values = []

        real_frames = []
        real_actions = []
        real_rewards = []
        real_values = []

        for timestep in range(0, imagined_observations.shape[1]):
            # for each step in episode
            img_frames.append([])

            for imagined_timestep in range(0, imagined_observations.shape[0]):
                # for each step in imagined trajectory
                imagined_observation = imagined_observations[imagined_timestep][
                    timestep
                ]

                self.update_env_state(self.env, imagined_observation)

                img_frame = self.env.render()
                img_frames[timestep].append(img_frame)

                # include rewards and values
                # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                current_imagined_rewards = {
                    component_name: float(value[imagined_timestep][timestep])
                    for component_name, value in imagined_rewards.items()
                }
                current_imagined_values = {
                    component_name: float(value[imagined_timestep][timestep])
                    for component_name, value in imagined_values.items()
                }
                img_rewards.append(current_imagined_rewards)
                img_values.append(current_imagined_values)

                # include actions
                if actions.shape[-1] == 2:
                    # if using continuous lunar lander env
                    img_actions.append(
                        {
                            # "main_engine": imagined_actions[imagined_timestep][timestep][0].cpu().numpy(),
                            # "side_engines": imagined_actions[imagined_timestep][timestep][1].cpu().numpy(),
                            "main_engine": float(
                                imagined_actions[imagined_timestep][timestep][0]
                            ),
                            "side_engines": float(
                                imagined_actions[imagined_timestep][timestep][1]
                            ),
                        }
                    )

            # actual trajectories (if provided)
            # TODO: encapsulate env state setting so its not repeated
            if (
                observations is not None
                and actions is not None
                and rewards is not None
                and values is not None
            ):
                real_frames.append([])

                for imagined_timestep in range(0, imagined_observations.shape[0]):
                    # for each step in imagined trajectory
                    observation = observations[imagined_timestep][timestep]

                    self.update_env_state(self.env2, observation)

                    frame = self.env2.render()
                    real_frames[timestep].append(frame)

                    # include rewards and values
                    # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                    # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                    current_rewards = {
                        component_name: float(value[imagined_timestep][timestep])
                        for component_name, value in rewards.items()
                    }
                    current_values = {
                        component_name: float(value[imagined_timestep][timestep])
                        for component_name, value in values.items()
                    }
                    real_rewards.append(current_rewards)
                    real_values.append(current_values)

                    # include actions
                    if actions.shape[-1] == 2:
                        # if using continuous lunar lander env
                        real_actions.append(
                            {
                                # "main_engine": imagined_actions[imagined_timestep][timestep][0].cpu().numpy(),
                                # "side_engines": imagined_actions[imagined_timestep][timestep][1].cpu().numpy(),
                                "main_engine": float(
                                    actions[imagined_timestep][timestep][0]
                                ),
                                "side_engines": float(
                                    actions[imagined_timestep][timestep][1]
                                ),
                            }
                        )

        self.env.close()
        self.env2.close()

        # save gif of imagined trajectories
        for timestep in range(0, len(img_frames)):
            self.save_frames_as_gif(
                img_frames[timestep],
                img_actions,
                img_rewards,
                img_values,
                frames=real_frames[timestep],
                actions=real_actions,
                rewards=real_rewards,
                values=real_values,
                filename=f"lunar_lander_t{timestep}.gif",
            )


class FourRoomVisualizer(Visualizer):
    def __init__(self):
        self.env = gym.make("four-room-v0", render_mode="rgb_array")
        self.env.reset()
        # self.env2 = gym.make('foor-room-02', render_mode='rgb_array')
        self.env2 = copy.deepcopy(self.env)  # issues with box2d being copied
        self.env2.reset()

    def save_frames_as_gif(
        self,
        img_frames,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        frames=None,
        actions=None,
        rewards=None,
        values=None,
        path="./",
        filename="gym_animation.gif",
    ):

        # Create a figure with two subplots: one for the image and one for the annotations
        plot_actual_trajectory = (
            frames is not None
            and actions is not None
            and rewards is not None
            and values is not None
        )
        num_columns = 2 if plot_actual_trajectory else 1
        size = [6.4, 7.2] if plot_actual_trajectory else [6.4, 4.8]
        fig, axes = plt.subplots(
            num_columns, 2, gridspec_kw={"width_ratios": [3, 1]}, figsize=size
        )
        if plot_actual_trajectory:
            ((ax_img, ax_annot), (real_ax_img, real_ax_annot)) = axes
            ax_img.set_title("Imagined Trajectory")
            real_ax_img.set_title("Actual Trajectory")
        else:
            (ax_img, ax_annot) = axes
            ax_img.set_title("Imagined Trajectory")

        # Setup the image subplot
        ax_img.imshow(img_frames[0])
        # ax_img.axis('off')  # Turn off axis

        # Setup the annotation subplot
        ax_annot.axis("off")  # Turn off axis
        ax_annot.set_xlim(0, 1)
        ax_annot.set_ylim(0, 1)

        def annotate_frame(i, axis, actions, rewards, values):
            # Define a list of colors to cycle through
            colors = [
                "red",
                "green",
                "blue",
                "cyan",
                "magenta",
                "gold",
                "orange",
                "purple",
                "brown",
                "crimson",
                "lime",
                "navy",
            ]
            color_cycle = itertools.cycle(colors)

            # Clear previous annotations
            axis.clear()
            axis.axis("off")

            # Function to add annotations in the annotation panel
            def add_annotation(data_list, y_pos, color_iter, label):
                # Label section of text
                axis.text(0.1, y_pos, f"{label}", fontsize=9, color="black")
                y_pos -= 0.075

                if i < len(data_list):
                    for key, value in data_list[i].items():
                        # Check if value is an array and format appropriately
                        if isinstance(value, np.ndarray) and value.size == 1:
                            value = value.item()  # Convert single-value array to scalar
                        color = next(color_iter)
                        axis.text(
                            0.1, y_pos, f"{key}: {value:.2f}", fontsize=9, color=color
                        )
                        y_pos -= 0.075
                return y_pos

            y_pos = 0.95  # Start at the top of the annotation panel
            color_iter = itertools.cycle(
                color_cycle
            )  # Reset color iterator for each frame
            y_pos = add_annotation(actions, y_pos, color_iter, "ACTIONS")
            y_pos = add_annotation(rewards, y_pos, color_iter, "REWARDS")
            add_annotation(values, y_pos, color_iter, "VALUES")

        def animate(i):
            ax_img.imshow(img_frames[i])
            annotate_frame(
                i, ax_annot, imagined_actions, imagined_rewards, imagined_values
            )
            if plot_actual_trajectory:
                real_ax_img.imshow(frames[i])
                annotate_frame(i, real_ax_annot, actions, rewards, values)

        anim = animation.FuncAnimation(
            fig, animate, frames=len(img_frames), interval=50
        )
        anim.save(path + filename, writer="imagemagick", fps=1)
        plt.close(fig)

    def update_env_state(self, env, observations):
        # update agent location
        rounded_obs = observations.round()
        location = (int(rounded_obs[0].item()), int(rounded_obs[1].item()))
        # update items (if collected) - might need to map binary array to item locations
        collected = tuple(int(is_collected.item()) for is_collected in rounded_obs[2:])
        env.unwrapped.state = (location, collected)

    def visualize(
        self,
        imagined_observations,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        observations=None,
        actions=None,
        rewards=None,
        values=None,
        **kwargs,
    ):

        img_frames = []
        img_actions = []
        img_rewards = []
        img_values = []

        real_frames = []
        real_actions = []
        real_rewards = []
        real_values = []

        for timestep in range(0, imagined_observations.shape[1]):
            # for each step in episode
            img_frames.append([])

            for imagined_timestep in range(0, imagined_observations.shape[0]):
                # for each step in imagined trajectory
                imagined_observation = imagined_observations[imagined_timestep][
                    timestep
                ]

                self.update_env_state(self.env, imagined_observation)

                img_frame = self.env.render()
                img_frames[timestep].append(img_frame)

                # include rewards and values
                # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                current_imagined_rewards = {
                    component_name: float(value[imagined_timestep][timestep])
                    for component_name, value in imagined_rewards.items()
                }
                current_imagined_values = {
                    component_name: float(value[imagined_timestep][timestep])
                    for component_name, value in imagined_values.items()
                }
                img_rewards.append(current_imagined_rewards)
                img_values.append(current_imagined_values)

                # include actions
                # if actions.shape[-1] == 2:
                # if using continuous lunar lander env
                img_actions.append(
                    {
                        "LEFT": float(imagined_actions[imagined_timestep][timestep][0]),
                        "UP": float(imagined_actions[imagined_timestep][timestep][1]),
                        "RIGHT": float(
                            imagined_actions[imagined_timestep][timestep][2]
                        ),
                        "DOWN": float(imagined_actions[imagined_timestep][timestep][3]),
                    }
                )

            # actual trajectories (if provided)
            # TODO: encapsulate env state setting so its not repeated
            if (
                observations is not None
                and actions is not None
                and rewards is not None
                and values is not None
            ):
                real_frames.append([])

                for imagined_timestep in range(0, imagined_observations.shape[0]):
                    # for each step in imagined trajectory
                    observation = observations[imagined_timestep][timestep]

                    self.update_env_state(self.env2, observation)

                    frame = self.env2.render()
                    real_frames[timestep].append(frame)

                    # include rewards and values
                    # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                    # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                    current_rewards = {
                        component_name: float(value[imagined_timestep][timestep])
                        for component_name, value in rewards.items()
                    }
                    current_values = {
                        component_name: float(value[imagined_timestep][timestep])
                        for component_name, value in values.items()
                    }
                    real_rewards.append(current_rewards)
                    real_values.append(current_values)

                    # include actions
                    real_actions.append(
                        {
                            "LEFT": float(actions[imagined_timestep][timestep][0]),
                            "UP": float(actions[imagined_timestep][timestep][1]),
                            "RIGHT": float(actions[imagined_timestep][timestep][2]),
                            "DOWN": float(actions[imagined_timestep][timestep][3]),
                        }
                    )

        self.env.close()
        self.env2.close()

        # save gif of imagined trajectories
        for timestep in range(0, len(img_frames)):
            self.save_frames_as_gif(
                img_frames[timestep],
                img_actions,
                img_rewards,
                img_values,
                frames=real_frames[timestep],
                actions=real_actions,
                rewards=real_rewards,
                values=real_values,
                filename=f"four-room_t{timestep}.gif",
            )


class HalfCheetahVisualizer(Visualizer):
    def __init__(self):
        self.env = gym.make("HalfCheetah-v4", render_mode="rgb_array")
        self.env.reset()
        self.env2 = gym.make("HalfCheetah-v4", render_mode="rgb_array")
        # self.env2 = copy.deepcopy(self.env) # issues with box2d being copied
        self.env2.reset()

    def save_frames_as_gif(
        self,
        img_frames,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        frames=None,
        actions=None,
        rewards=None,
        values=None,
        path="./",
        filename="gym_animation.gif",
    ):

        # Create a figure with two subplots: one for the image and one for the annotations
        plot_actual_trajectory = (
            frames is not None
            and actions is not None
            and rewards is not None
            and values is not None
        )
        num_columns = 2 if plot_actual_trajectory else 1
        size = [6.4, 7.2] if plot_actual_trajectory else [6.4, 4.8]
        fig, axes = plt.subplots(
            num_columns, 2, gridspec_kw={"width_ratios": [3, 1]}, figsize=size
        )
        if plot_actual_trajectory:
            ((ax_img, ax_annot), (real_ax_img, real_ax_annot)) = axes
            ax_img.set_title("Imagined Trajectory")
            real_ax_img.set_title("Actual Trajectory")
        else:
            (ax_img, ax_annot) = axes
            ax_img.set_title("Imagined Trajectory")

        # Setup the image subplot
        ax_img.imshow(img_frames[0])
        # ax_img.axis('off')  # Turn off axis

        # Setup the annotation subplot
        ax_annot.axis("off")  # Turn off axis
        ax_annot.set_xlim(0, 1)
        ax_annot.set_ylim(0, 1)

        def annotate_frame(i, axis, actions, rewards, values):
            # Define a list of colors to cycle through
            colors = [
                "red",
                "green",
                "blue",
                "cyan",
                "magenta",
                "gold",
                "orange",
                "purple",
                "brown",
                "crimson",
                "lime",
                "navy",
            ]
            color_cycle = itertools.cycle(colors)

            # Clear previous annotations
            axis.clear()
            axis.axis("off")

            # Function to add annotations in the annotation panel
            def add_annotation(data_list, y_pos, color_iter, label):
                # Label section of text
                axis.text(0.1, y_pos, f"{label}", fontsize=9, color="black")
                y_pos -= 0.075

                if i < len(data_list):
                    for key, value in data_list[i].items():
                        # Check if value is an array and format appropriately
                        if isinstance(value, np.ndarray) and value.size == 1:
                            value = value.item()  # Convert single-value array to scalar
                        color = next(color_iter)
                        axis.text(
                            0.1, y_pos, f"{key}: {value:.2f}", fontsize=9, color=color
                        )
                        y_pos -= 0.075
                return y_pos

            y_pos = 0.95  # Start at the top of the annotation panel
            color_iter = itertools.cycle(
                color_cycle
            )  # Reset color iterator for each frame
            y_pos = add_annotation(actions, y_pos, color_iter, "ACTIONS")
            y_pos = add_annotation(rewards, y_pos, color_iter, "REWARDS")
            add_annotation(values, y_pos, color_iter, "VALUES")

        def animate(i):
            ax_img.imshow(img_frames[i])
            annotate_frame(
                i, ax_annot, imagined_actions, imagined_rewards, imagined_values
            )
            if plot_actual_trajectory:
                real_ax_img.imshow(frames[i])
                annotate_frame(i, real_ax_annot, actions, rewards, values)

        anim = animation.FuncAnimation(
            fig, animate, frames=len(img_frames), interval=50
        )
        anim.save(path + filename, writer="imagemagick", fps=1)
        # TODO: fix teardown OSMesa error
        # plt.close(fig)

    def update_env_state(self, env, observations):
        t1 = env.unwrapped.data.qpos
        t2 = env.unwrapped.data.qvel
        qpos =  np.concatenate((observations[:8].cpu().numpy(), np.array([t1[8]])), axis=0)  # need to update xpos of head of cheetah somehow! not in obs
        qvel = observations[8:].cpu().numpy()
        env.unwrapped.set_state(qpos, qvel)

    def visualize(
        self,
        imagined_observations,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        observations=None,
        actions=None,
        rewards=None,
        values=None,
        **kwargs,
    ):

        img_frames = []
        img_actions = []
        img_rewards = []
        img_values = []

        real_frames = []
        real_actions = []
        real_rewards = []
        real_values = []

        for timestep in range(0, imagined_observations.shape[1]):
            # for each step in episode
            img_frames.append([])

            for imagined_timestep in range(0, imagined_observations.shape[0]):
                # for each step in imagined trajectory
                imagined_observation = imagined_observations[imagined_timestep][
                    timestep
                ]

                self.update_env_state(self.env, imagined_observation)

                img_frame = self.env.render()
                img_frames[timestep].append(img_frame)

                # include rewards and values
                # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                current_imagined_rewards = {
                    component_name: float(value[imagined_timestep][timestep])
                    for component_name, value in imagined_rewards.items()
                }
                current_imagined_values = {
                    component_name: float(value[imagined_timestep][timestep])
                    for component_name, value in imagined_values.items()
                }
                img_rewards.append(current_imagined_rewards)
                img_values.append(current_imagined_values)

                # include actions
                img_actions.append(
                    {
                        # "main_engine": imagined_actions[imagined_timestep][timestep][0].cpu().numpy(),
                        # "side_engines": imagined_actions[imagined_timestep][timestep][1].cpu().numpy(),
                        "back_thigh": float(
                            imagined_actions[imagined_timestep][timestep][0]
                        ),
                        "back_shin": float(
                            imagined_actions[imagined_timestep][timestep][1]
                        ),
                        "back_foot": float(
                            imagined_actions[imagined_timestep][timestep][2]
                        ),
                        "front_thigh": float(
                            imagined_actions[imagined_timestep][timestep][3]
                        ),
                        "front_shin": float(
                            imagined_actions[imagined_timestep][timestep][4]
                        ),
                        "front_foot": float(
                            imagined_actions[imagined_timestep][timestep][5]
                        ),
                    }
                )

            # actual trajectories (if provided)
            # TODO: encapsulate env state setting so its not repeated
            if (
                observations is not None
                and actions is not None
                and rewards is not None
                and values is not None
            ):
                real_frames.append([])

                for imagined_timestep in range(0, imagined_observations.shape[0]):
                    # for each step in imagined trajectory
                    observation = observations[imagined_timestep][timestep]

                    self.update_env_state(self.env2, observation)

                    frame = self.env2.render()
                    real_frames[timestep].append(frame)

                    # include rewards and values
                    # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                    # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                    current_rewards = {
                        component_name: float(value[imagined_timestep][timestep])
                        for component_name, value in rewards.items()
                    }
                    current_values = {
                        component_name: float(value[imagined_timestep][timestep])
                        for component_name, value in values.items()
                    }
                    real_rewards.append(current_rewards)
                    real_values.append(current_values)

                    # include actions

                    real_actions.append(
                        {
                            # "main_engine": imagined_actions[imagined_timestep][timestep][0].cpu().numpy(),
                            # "side_engines": imagined_actions[imagined_timestep][timestep][1].cpu().numpy(),
                            "back_thigh": float(
                                actions[imagined_timestep][timestep][0]
                            ),
                            "back_shin": float(
                                actions[imagined_timestep][timestep][1]
                            ),
                            "back_foot": float(
                                actions[imagined_timestep][timestep][2]
                            ),
                            "front_thigh": float(
                                actions[imagined_timestep][timestep][3]
                            ),
                            "front_shin": float(
                                actions[imagined_timestep][timestep][4]
                            ),
                            "front_foot": float(
                                actions[imagined_timestep][timestep][5]
                            ),
                        }
                    )

        self.env.close()
        self.env2.close()

        # save gif of imagined trajectories
        for timestep in range(0, len(img_frames)):
            self.save_frames_as_gif(
                img_frames[timestep],
                img_actions,
                img_rewards,
                img_values,
                frames=real_frames[timestep],
                actions=real_actions,
                rewards=real_rewards,
                values=real_values,
                filename=f"half_cheetah_t{timestep}.gif",
            )


class SuperMarioVisualizer(Visualizer):
    def __init__(self):
        self.env = gym.make("mo-supermario-v0", render_mode="rgb_array")
        self.env.reset()
        # self.env2 = gym.make("LunarLander-v2", render_mode="rgb_array")
        self.env2 = copy.deepcopy(self.env)
        self.env2.reset()

    def save_frames_as_gif(
        self,
        img_frames,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        frames=None,
        actions=None,
        rewards=None,
        values=None,
        path="./",
        filename="gym_animation.gif",
    ):

        # Create a figure with two subplots: one for the image and one for the annotations
        plot_actual_trajectory = (
            frames is not None
            and actions is not None
            and rewards is not None
            and values is not None
        )
        num_columns = 2 if plot_actual_trajectory else 1
        size = [6.4, 7.2] if plot_actual_trajectory else [6.4, 4.8]
        fig, axes = plt.subplots(
            num_columns, 2, gridspec_kw={"width_ratios": [3, 1]}, figsize=size
        )
        if plot_actual_trajectory:
            ((ax_img, ax_annot), (real_ax_img, real_ax_annot)) = axes
            ax_img.set_title("Imagined Trajectory")
            real_ax_img.set_title("Actual Trajectory")
        else:
            (ax_img, ax_annot) = axes
            ax_img.set_title("Imagined Trajectory")

        # Setup the image subplot
        ax_img.imshow(img_frames[0])
        # ax_img.axis('off')  # Turn off axis

        # Setup the annotation subplot
        ax_annot.axis("off")  # Turn off axis
        ax_annot.set_xlim(0, 1)
        ax_annot.set_ylim(0, 1)

        def annotate_frame(i, axis, actions, rewards, values):
            # Define a list of colors to cycle through
            colors = [
                "red",
                "green",
                "blue",
                "cyan",
                "magenta",
                "gold",
                "orange",
                "purple",
                "brown",
                "crimson",
                "lime",
                "navy",
            ]
            color_cycle = itertools.cycle(colors)

            # Clear previous annotations
            axis.clear()
            axis.axis("off")

            # Function to add annotations in the annotation panel
            def add_annotation(data_list, y_pos, color_iter, label):
                # Label section of text
                axis.text(0.1, y_pos, f"{label}", fontsize=9, color="black")
                y_pos -= 0.075

                if i < len(data_list):
                    for key, value in data_list[i].items():
                        # Check if value is an array and format appropriately
                        if isinstance(value, np.ndarray) and value.size == 1:
                            value = value.item()  # Convert single-value array to scalar
                        color = next(color_iter)
                        axis.text(
                            0.1, y_pos, f"{key}: {value:.2f}", fontsize=9, color=color
                        )
                        y_pos -= 0.075
                return y_pos

            y_pos = 0.95  # Start at the top of the annotation panel
            color_iter = itertools.cycle(
                color_cycle
            )  # Reset color iterator for each frame
            y_pos = add_annotation(actions, y_pos, color_iter, "ACTIONS")
            y_pos = add_annotation(rewards, y_pos, color_iter, "REWARDS")
            add_annotation(values, y_pos, color_iter, "VALUES")

        def animate(i):
            ax_img.imshow(img_frames[i])
            annotate_frame(
                i, ax_annot, imagined_actions, imagined_rewards, imagined_values
            )
            if plot_actual_trajectory:
                real_ax_img.imshow(frames[i])
                annotate_frame(i, real_ax_annot, actions, rewards, values)

        anim = animation.FuncAnimation(
            fig, animate, frames=len(img_frames), interval=50
        )
        anim.save(path + filename, writer="imagemagick", fps=1)
        plt.close(fig)

    def update_env_state(self, env, observations):
        mario_env = env.unwrapped
        # print(mario_env)

    def visualize(
        self,
        imagined_observations,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        observations=None,
        actions=None,
        rewards=None,
        values=None,
        **kwargs,
    ):

        img_frames = []
        img_actions = []
        img_rewards = []
        img_values = []

        real_frames = []
        real_actions = []
        real_rewards = []
        real_values = []

        for timestep in range(0, imagined_observations.shape[1]):
            # for each step in episode
            img_frames.append([])

            for imagined_timestep in range(0, imagined_observations.shape[0]):
                # for each step in imagined trajectory
                imagined_observation = imagined_observations[imagined_timestep][
                    timestep
                ]

                self.update_env_state(self.env, imagined_observation)

                img_frame = self.env.render()
                img_frames[timestep].append(img_frame)

                # include rewards and values
                # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                current_imagined_rewards = {
                    component_name: float(value[imagined_timestep][timestep])
                    for component_name, value in imagined_rewards.items()
                }
                current_imagined_values = {
                    component_name: float(value[imagined_timestep][timestep])
                    for component_name, value in imagined_values.items()
                }
                img_rewards.append(current_imagined_rewards)
                img_values.append(current_imagined_values)

                # include actions
                if actions.shape[-1] == 2:
                    # if using continuous lunar lander env
                    img_actions.append(
                        {
                            # "main_engine": imagined_actions[imagined_timestep][timestep][0].cpu().numpy(),
                            # "side_engines": imagined_actions[imagined_timestep][timestep][1].cpu().numpy(),
                            "main_engine": float(
                                imagined_actions[imagined_timestep][timestep][0]
                            ),
                            "side_engines": float(
                                imagined_actions[imagined_timestep][timestep][1]
                            ),
                        }
                    )

            # actual trajectories (if provided)
            # TODO: encapsulate env state setting so its not repeated
            if (
                observations is not None
                and actions is not None
                and rewards is not None
                and values is not None
            ):
                real_frames.append([])

                for imagined_timestep in range(0, imagined_observations.shape[0]):
                    # for each step in imagined trajectory
                    observation = observations[imagined_timestep][timestep]

                    self.update_env_state(self.env2, observation)

                    frame = self.env2.render()
                    real_frames[timestep].append(frame)

                    # include rewards and values
                    # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                    # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                    current_rewards = {
                        component_name: float(value[imagined_timestep][timestep])
                        for component_name, value in rewards.items()
                    }
                    current_values = {
                        component_name: float(value[imagined_timestep][timestep])
                        for component_name, value in values.items()
                    }
                    real_rewards.append(current_rewards)
                    real_values.append(current_values)

                    # include actions
                    if actions.shape[-1] == 2:
                        # if using continuous lunar lander env
                        real_actions.append(
                            {
                                # "main_engine": imagined_actions[imagined_timestep][timestep][0].cpu().numpy(),
                                # "side_engines": imagined_actions[imagined_timestep][timestep][1].cpu().numpy(),
                                "main_engine": float(
                                    actions[imagined_timestep][timestep][0]
                                ),
                                "side_engines": float(
                                    actions[imagined_timestep][timestep][1]
                                ),
                            }
                        )

        self.env.close()
        self.env2.close()

        # save gif of imagined trajectories
        for timestep in range(0, len(img_frames)):
            self.save_frames_as_gif(
                img_frames[timestep],
                img_actions,
                img_rewards,
                img_values,
                frames=real_frames[timestep],
                actions=real_actions,
                rewards=real_rewards,
                values=real_values,
                filename=f"supermario_t{timestep}.gif",
            )


class ThreeDOFInspectionVisualizer(Visualizer):
    def __init__(self, output_path: str = "/tmp/inspection_visualization"):
        self.save_dir = Path(output_path)
        Path.mkdir(self.save_dir, exist_ok=True)

    def visualize(
        self,
        imagined_observations,
        imagined_actions,
        imagined_rewards,
        imagined_values,
        model_observations=None,
        model_actions=None,
        model_rewards=None,
        model_values=None,
        observations=None,
        actions=None,
        rewards=None,
        values=None,
        episode_index=0,
        alternative_obs=False,
        normalized_obs=False,
        **kwargs,
    ):

        # visualize imagination
        # data = {
        #     "img_obs": imagined_observations,
        #     "img_actions": imagined_actions,
        #     "img_rewards": imagined_rewards,
        #     "img_values": imagined_values,
        # }

        # animator = ThreeDOFInspectionFigure(data_dict=data, save_dir=self.save_dir)
        # episode_count = 1
        # fig = animator.make_multi_episode_figure(episode_count)
        # # fig.show()
        # fig.write_html(file=self.save_dir / f'imagined-inspection-figure.html')
        # animator.write_video(file_name='imagined-inspection')

        if (
            observations is not None
            and actions is not None
            and rewards is not None
            and values is not None
        ):
            data = {
                "img_obs": observations,
                "img_actions": actions,
                "img_rewards": rewards,
                "img_values": values,

                "model_obs": model_observations,
                "model_actions": model_actions,
                "model_rewards": model_rewards,
                "model_values": model_values,

                # "obs": obs,                   # TODO: enable side-by-side comparison with actual trajectory
                # "actions": actions,
                # "rewards": rewards,
                # "values": values,
            }

            animator = ThreeDOFInspectionFigure(data_dict=data, save_dir=self.save_dir, alternative_obs=alternative_obs, normalized_obs=normalized_obs)
            episode_count = 1
            fig = animator.make_multi_episode_figure(episode_count)
            # fig.show()
            fig.write_html(file=self.save_dir / f'actual-inspection-figure.html')
            animator.write_video(file_name=f'actual-inspection-alt_obs-oob10x-{episode_index}-{kwargs["trained_for"]}k-{kwargs["step"]}')


def load_pickle_file(file_path):
    """
    Load the contents of a pickle file.

    :param file_path: Path to the pickle file.
    :return: Data loaded from the pickle file.
    """
    with open(file_path, "rb") as file:
        data = pickle.load(file)
    return data


if __name__ == "__main__":
    # Default Visualization Code
    # pickle_file_path = "/opt/project/logs/runs/dreamer_vfd/four-room-v0/ds_8_ss_8_bs_32_sl_32_te_5/seed_5/eval_data.pkl"
    # pickle_file_path = "/opt/project/logs/runs/dreamer_vfd/mo-halfcheetah-v4/ds_32_ss_32/eval_data.pkl"
    # pickle_file_path = '/opt/project/logs/runs/dreamer_vfd/mo-lunar-lander-continuous-v2/pretrained/du_256_ts_500k_te_8/eval_data.pkl'
    # pickle_file_path = "/home/john/AFRL/vfd/dreamer-vfd/logs/runs/dreamer_vfd/SingleAgentInspectionEnv-v0/baseline/eval_data.pkl"

    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_inspection/baseline/eval_data.pkl"
    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_inspection_oob10x/baseline/eval_data.pkl"
    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_inspection_oob10x/cem/eval_data.pkl"
    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_alt_obs/baseline/eval_data.pkl"

    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_trials/baseline_6dof_alt_obs_norm_10x-oob-crash-points-success_0x-deltav/eval_data.pkl"
    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_trials/baseline_6dof_no-illum/eval_data.pkl"
    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_trials/baseline_6dof_no-illum_alt-obs/eval_data.pkl"
    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_trials/baseline_6dof_no-illum_alt-obs_10x-oob-crash/eval_data.pkl"
    # pickle_file_path = "/data/petabyte/dreamer_vfd/6dof_trials/baseline_6dof_alt_obs_norm_10x-oob-crash-points-success-live_0x-deltav-facing/eval_data.pkl"








    pickle_file_path1 = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/10k_eval_data.pkl"
    pickle_file_path2 = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/20k_eval_data.pkl"
    pickle_file_path3 = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/30k_eval_data.pkl"
    pickle_file_path4 = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/40k_eval_data.pkl"
    pickle_file_path5 = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/50k_eval_data.pkl"
    pickle_file_path6 = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/200k_eval_data.pkl"

    data_paths = (pickle_file_path1, pickle_file_path2, pickle_file_path3, pickle_file_path4, pickle_file_path5, pickle_file_path6)
    trained_fors = (10, 20, 30, 40, 50, 200)

    # data_paths = (pickle_file_path2, pickle_file_path3, pickle_file_path4, pickle_file_path5, pickle_file_path6)
    # trained_fors = (20, 30, 40, 50, 200)

    for eval_episode_index in range(0,10):
        for pickle_file_path, trained_for in zip(data_paths,trained_fors):

            # TODO: move to Visualizer constructor
            data = load_pickle_file(pickle_file_path)
            # parse stored visualization data from dataframe
            action_dims = 6

            # eval_episode_index = 1

            # FULL EPISODES
            try:

                alternative_obs = True
                normalized_obs = False

                # full plan
                trajectory_data = data["trajectory"][eval_episode_index]
                obs = None
                actions = None
                rewards = None
                values = None
                for step_data in trajectory_data:
                    step_obs, step_actions, step_rewards, step_values = map(
                        step_data.get, ("obs", "actions", "rewards", "values")
                    )
                    if obs is None:
                        # first step in actual trajectory
                        obs = step_obs
                        actions = step_actions
                        rewards = step_rewards
                        values = step_values
                    else:
                        # concatenate additional steps' data along first dim
                        obs = torch.cat([obs, step_obs], dim=0)
                        actions = torch.cat([actions, step_actions], dim=0)
                        rewards = {
                            key: torch.cat([rewards[key], step_rewards[key]], dim=0)
                            for key in step_rewards.keys()
                        }
                        values = {
                            key: torch.cat([values[key], step_values[key]], dim=0)
                            for key in step_values.keys()
                        }
                visualizer = ThreeDOFInspectionVisualizer()

                # reshaping CEM visualization data
                actions = actions.view(-1, 1, action_dims)
                # img_actions = img_actions.view(-1, 1, action_dims)

                visualizer.visualize(
                    None,
                    None,
                    None,
                    None,
                    model_observations=obs,
                    model_actions=actions,
                    model_rewards=rewards,
                    model_values=values,
                    observations=obs,
                    actions=actions,
                    rewards=rewards,
                    values=values,
                    episode_index=eval_episode_index,
                    alternative_obs=alternative_obs,
                    normalized_obs=normalized_obs,
                    step=0,
                    trained_for=trained_for
                )

            except Exception as ex:
                print(ex)


        # # partial episodes
        # for timestep in range(0, 500, 17):
        #     try:

        #         alternative_obs = True
        #         normalized_obs = False

        #         # visualization_data = data["visualize"][eval_episode_index][timestep][0]
        #         visualization_data = data["plan"][eval_episode_index][timestep]
        #         img_obs, img_actions, img_rewards, img_values = map(
        #             visualization_data.get,
        #             ("imagined_obs", "imagined_actions", "imagined_rewards", "imagined_values"),
        #         )
        #         trajectory_data = data["trajectory"][eval_episode_index][
        #             timestep : timestep + visualization_data["imagined_obs"].shape[0]
        #         ]
        #         # get imagined values
        #         model_obs = []
        #         model_actions = []
        #         model_rewards = {}
        #         model_values = {}
        #         for i, step_date in enumerate(trajectory_data):
        #             model_data = data["plan"][eval_episode_index][timestep + i]
        #             i_model_obs, i_model_actions, i_model_rewards, i_model_values = map(
        #                 model_data.get,
        #                 ("imagined_obs", "imagined_actions", "imagined_rewards", "imagined_values"),
        #             )
        #             model_obs.append(i_model_obs[0])
        #             model_actions.append(i_model_actions[0])
        #             for comp, tensor in i_model_rewards.items():
        #                 if comp in model_rewards:
        #                     model_rewards[comp].append(tensor[0])
        #                 else:
        #                     model_rewards[comp] = [tensor[0]]
        #             # model_rewards.append(i_model_rewards[0])
        #             # model_values.append(i_model_values[0])
        #             for comp, tensor in i_model_values.items():
        #                 if comp in model_values:
        #                     model_values[comp].append(tensor[0])
        #                 else:
        #                     model_values[comp] = [tensor[0]]


        #         obs = None
        #         actions = None
        #         rewards = None
        #         values = None
        #         for step_data in trajectory_data:
        #             step_obs, step_actions, step_rewards, step_values = map(
        #                 step_data.get, ("obs", "actions", "rewards", "values")
        #             )
        #             if obs is None:
        #                 # first step in actual trajectory
        #                 obs = step_obs
        #                 actions = step_actions
        #                 rewards = step_rewards
        #                 values = step_values
        #             else:
        #                 # concatenate additional steps' data along first dim
        #                 obs = torch.cat([obs, step_obs], dim=0)
        #                 actions = torch.cat([actions, step_actions], dim=0)
        #                 rewards = {
        #                     key: torch.cat([rewards[key], step_rewards[key]], dim=0)
        #                     for key in step_rewards.keys()
        #                 }
        #                 values = {
        #                     key: torch.cat([values[key], step_values[key]], dim=0)
        #                     for key in step_values.keys()
        #                 }


        #         # obs, actions, rewards, values = map(visualization_data.get, ('obs', "actions", "rewards", "values"))

        #         # Visualize one of the evaluation episodes
        #         # visualizer = LunarLanderVisualizer()
        #         # visualizer = FourRoomVisualizer()
        #         # visualizer = HalfCheetahVisualizer()
        #         # visualizer = SuperMarioVisualizer()
        #         visualizer = ThreeDOFInspectionVisualizer()

        #         # reshaping CEM visualization data
        #         actions = actions.view(-1, 1, action_dims)
        #         img_actions = img_actions.view(-1, 1, action_dims)

        #         visualizer.visualize(
        #             img_obs,
        #             img_actions,
        #             img_rewards,
        #             img_values,
        #             model_observations=model_obs,
        #             model_actions=model_actions,
        #             model_rewards=model_rewards,
        #             model_values=model_values,
        #             observations=obs,
        #             actions=actions,
        #             rewards=rewards,
        #             values=values,
        #             episode_index=eval_episode_index,
        #             alternative_obs=alternative_obs,
        #             normalized_obs=normalized_obs,
        #             step=timestep,
        #             trained_for=trained_for
        #         )


        #     except:
        #         continue
