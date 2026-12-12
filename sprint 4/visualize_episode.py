import numpy as np
import matplotlib.pyplot as plt

data = np.load("dataset/demo/episode_0000.npz")
obs = data['obs']
print(obs.shape)  # (28, 84, 84, 3)
actions = data['actions']
print(actions.shape)  # (28, 8)

steps = [0, 10, 20, 27]

fig, axs = plt.subplots(figsize=(14, 6), nrows=1, ncols=4)

for i, step in enumerate(steps):
    axs[i].imshow(obs[step])
    axs[i].set_title(f'Шаг {step}')
    axs[i].axis('off')

    action_text = ', '.join(f'{a:.2f}' for a in actions[step])
    axs[i].text(0.02, -0.15, action_text,
                transform=axs[i].transAxes, fontsize=8,)

plt.show()
fig.savefig('episode_frames.png')