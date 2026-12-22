if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "/home/$USER/miniconda3/etc/profile.d/conda.sh" ]; then
  source "/home/$USER/miniconda3/etc/profile.d/conda.sh"
fi

conda activate g1deploy

export PYTHONPATH="$PWD/src:$PWD/unitree_mujoco/simulate_python"
export G1_DEPLOY_HOME="$PWD"
export G1_UNITREE_XML="$PWD/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
export SM_REPO="$PWD"
export SM_BRIDGE_HOME="$PWD/scripts/deploy/bridge"
