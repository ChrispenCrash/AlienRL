# AlienRL: An RL Environment for Assetto Corsa with PPO implementation

In this project, we have developed a reinforcement learning environment for the racing simulator Assetto Corsa. The environment is based on the OpenAI Gym interface and is designed to be used with the Proximal Policy Optimization (PPO) algorithm. The environment is designed to be used with the [Assetto Corsa Content Manager](https://assettocorsa.club/content-manager.html).

<!-- [![AlienRL](https://img.youtube.com/vi/A5KJDpCzn-w/0.jpg)](https://www.youtube.com/watch?v=A5KJDpCzn-w) -->

<table>
    <tr>
        <td colspan="2">
            <a href="http://www.youtube.com/watch?feature=player_embedded&v=A5KJDpCzn-w
" target="_blank"><img src="http://img.youtube.com/vi/A5KJDpCzn-w/0.jpg" 
alt="AlienRL" width="600" height="400" border="10" /></a>   
        </td>
    </tr>
    <tr>
        <td colspan="2">
            <img src="./Figures/AlienRL.png" width="600" alt="Alt text for the wide image" style="background-color:white; border: 10px solid white"> 
        </td>
    </tr>
    <tr>
        <td>
            <img src="./Figures/stig.gif" width="300" alt="Alt text for the gif">
        </td>
        <td>
            <img src="./Figures/crash.gif" width="300" alt="Alt text for the gif">
        </td>
    </tr>
    <tr>
        <td colspan="2">
            <img src="./Figures/Neural Network Architecture.png" width="600" alt="Alt text for the wide image" style="background-color:white; border: 10px solid white"> 
        </td>
    </tr>
    <tr>
        <td rowspan="2">
            <img src="./Figures/preprocessed_framestack.png" width="300" alt="Alt text for the gif" style="background-color:white; border: 10px solid white">
        </td>
        <td>
            <img src="./Figures/3rd person view.png" width="300" alt="Alt text for the gif" >
        </td>
    </tr>
    <tr>
        <td>
            <img src="./Figures/Nordschleife Circuit.png" width="300" alt="Alt text for the gif" style="border: 10px solid white">
        </td>
    </tr>  
</table>

## Setup & Usage

1. Install dependencies with [`uv`](https://docs.astral.sh/uv/):
   ```bash
   uv sync
   ```
2. Start Assetto Corsa in **1280x720 windowed mode**.
3. Run asynchronous PPO training (recommended) or synchronous pause-to-update training:
   ```bash
   uv run python train_mt.py
   # or
   uv run python train.py
   ```
   Pass `--help` to either script to inspect available CLI flags (`--timesteps`, `--buffer-size`, `--batch-size`, `--epochs`, `--use-vision`, `--resume`, `--udp-telemetry`, etc.).
4. Run tests:
   ```bash
   uv run pytest
   ```
