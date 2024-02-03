import matplotlib.pyplot as plt
from matplotlib import animation
import pandas as pd
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import VIEWPORT_W, VIEWPORT_H, SCALE, LEG_DOWN, FPS, LEG_AWAY
from Box2D import b2Vec2
import pickle
import itertools
import numpy as np

# TODO: convert to correct env
import mo_gymnasium


class Visualizer:

    def visualize(self, imagined_observations, imagined_actions, imagined_rewards, imagined_values, **kwargs):
        raise NotImplementedError("Subclasses must implement the `visualize` method")


class LunarLanderVisualizer(Visualizer):
    def __init__(self):
        self.env = gym.make('LunarLander-v2', render_mode='rgb_array')
        self.env.reset()

    def save_frames_as_gif(self, frames, imagined_actions, imagined_rewards, imagined_values, path='./', filename='gym_animation.gif'):

        # Create a figure with two subplots: one for the image and one for the annotations
        fig, (ax_img, ax_annot) = plt.subplots(1, 2, gridspec_kw={'width_ratios': [3, 1]})

        # Setup the image subplot
        ax_img.imshow(frames[0])
        ax_img.axis('off')  # Turn off axis

        # Setup the annotation subplot
        ax_annot.axis('off')  # Turn off axis
        ax_annot.set_xlim(0, 1)
        ax_annot.set_ylim(0, 1)

        def annotate_frame(i):
            # Define a list of colors to cycle through
            colors = [
                'red',
                'green',
                'blue',
                'cyan',
                'magenta',
                'gold',
                'orange',
                'purple',
                'brown',
                'crimson',
                'lime',
                'navy'
            ]
            color_cycle = itertools.cycle(colors)

            # Clear previous annotations
            ax_annot.clear()
            ax_annot.axis('off')

            # Function to add annotations in the annotation panel
            def add_annotation(data_list, y_pos, color_iter, label):
                # Label section of text
                ax_annot.text(0.1, y_pos, f"{label}", fontsize=9, color="black")
                y_pos -= 0.05

                if i < len(data_list):
                    for key, value in data_list[i].items():
                        # Check if value is an array and format appropriately
                        if isinstance(value, np.ndarray) and value.size == 1:
                            value = value.item()  # Convert single-value array to scalar
                        color = next(color_iter)
                        ax_annot.text(0.1, y_pos, f"{key}: {value:.2f}", fontsize=9, color=color)
                        y_pos -= 0.05
                return y_pos

            y_pos = 0.95  # Start at the top of the annotation panel
            color_iter = itertools.cycle(color_cycle)  # Reset color iterator for each frame
            y_pos = add_annotation(imagined_actions, y_pos, color_iter, "ACTIONS")
            y_pos = add_annotation(imagined_rewards, y_pos, color_iter, "REWARDS")
            add_annotation(imagined_values, y_pos, color_iter, "VALUES")

        def animate(i):
            ax_img.imshow(frames[i])
            annotate_frame(i)

        anim = animation.FuncAnimation(fig, animate, frames=len(frames), interval=50)
        anim.save(path + filename, writer='imagemagick', fps=2)
        plt.close(fig)

    def visualize(self, imagined_observations, imagined_actions, imagined_rewards, imagined_values, **kwargs):

        frames = []
        actions = []
        rewards = []
        values = []

        for timestep in range(0, imagined_observations.shape[1]):
            # for each step in episode
            frames.append([])

            for imagined_timestep in range(0, imagined_observations.shape[0]):
                # for each step in imagined trajectory
                imagined_observation = imagined_observations[imagined_timestep][timestep]

                x_pos = float((imagined_observation[0] * (VIEWPORT_W / SCALE / 2)) + (VIEWPORT_W / SCALE / 2))
                y_pos = float((imagined_observation[1] * (VIEWPORT_H / SCALE / 2)) + (self.env.unwrapped.helipad_y + LEG_DOWN / SCALE))
                x_vel = float((imagined_observation[2] * FPS) / (VIEWPORT_W / SCALE / 2))
                y_vel = float((imagined_observation[3] * FPS) / (VIEWPORT_H / SCALE / 2))
                angle = float(imagined_observation[4])
                angular_vel = float((imagined_observation[5] * FPS) / 20.0)

                self.env.unwrapped.lander.position = b2Vec2(x_pos, y_pos)
                self.env.unwrapped.lander.linearVelcoity = b2Vec2(x_vel, y_vel)
                self.env.unwrapped.lander.angle = angle
                self.env.unwrapped.lander.angularVelocity = angular_vel

                # right leg
                right_leg_x_pos = x_pos - (LEG_AWAY / SCALE)
                self.env.unwrapped.legs[0].position = b2Vec2(right_leg_x_pos, y_pos)
                self.env.unwrapped.legs[0].angle = angle - 0.05
                # left leg
                left_leg_x_pos = x_pos + (LEG_AWAY / SCALE)
                self.env.unwrapped.legs[1].position = b2Vec2(left_leg_x_pos, y_pos)
                self.env.unwrapped.legs[1].angle = angle + 0.05

                frame = self.env.render()
                frames[timestep].append(frame)

                # include rewards and values
                # current_imagined_rewards = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_rewards.items()}
                # current_imagined_values = {component_name: value[imagined_timestep][timestep].cpu().numpy() for component_name, value in imagined_values.items()}
                current_imagined_rewards = {component_name: float(value[imagined_timestep][timestep]) for component_name, value in imagined_rewards.items()}
                current_imagined_values = {component_name: float(value[imagined_timestep][timestep]) for component_name, value in imagined_values.items()}
                rewards.append(current_imagined_rewards)
                values.append(current_imagined_values)

                # include actions
                if len(imagined_actions[imagined_timestep][timestep]) == 2:
                    # if using continuous lunar lander env
                    actions.append({
                        # "main_engine": imagined_actions[imagined_timestep][timestep][0].cpu().numpy(),
                        # "side_engines": imagined_actions[imagined_timestep][timestep][1].cpu().numpy(),
                        "main_engine": float(imagined_actions[imagined_timestep][timestep][0]),
                        "side_engines": float(imagined_actions[imagined_timestep][timestep][1]),
                    })

        self.env.close()

        # save gif of imagined trajectories
        for timestep in range(0, len(frames)):
            self.save_frames_as_gif(frames[timestep], actions, rewards, values, filename=f"lunar_lander_t{timestep}.gif")


def load_pickle_file(file_path):
    """
    Load the contents of a pickle file.

    :param file_path: Path to the pickle file.
    :return: Data loaded from the pickle file.
    """
    with open(file_path, 'rb') as file:
        data = pickle.load(file)
    return data


if __name__ == "__main__":
    pickle_file_path = '/opt/project/logs/runs/dreamer_vfd/mo-lunar-lander-continuous-v2/ds_32_ss_32_bs_32_sl_32_te_8/seed_5/eval_data.pkl'
    # pickle_file_path = '/opt/project/logs/runs/dreamer_vfd/mo-lunar-lander-continuous-v2/pretrained/du_256_ts_500k_te_8/eval_data.pkl'
    data = load_pickle_file(pickle_file_path)
    # parse stored visualization data from dataframe
    eval_episode_index = 1
    timestep = 0
    visualization_data = data['visualize'][eval_episode_index][timestep][0]

    img_obs, img_actions, img_rewards, img_values = map(visualization_data.get, ('imagined_obs', "imagined_actions", "imagined_rewards", "imagined_values"))

    # Visualize one of the evaluation episodes
    visualizer = LunarLanderVisualizer()
    visualizer.visualize(img_obs, img_actions, img_rewards, img_values)
