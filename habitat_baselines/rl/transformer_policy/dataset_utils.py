import os, pickle, time
from this import d
from typing import Any, ClassVar, Dict, List, Tuple, Union, Optional
import itertools as its
from collections import deque

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
import numba


from habitat import Config, logger
from habitat_baselines.common.tensor_dict import TensorDict


def read_dataset_mixed(
    config: Config,
    verbose: bool,
    rng: np.random.Generator,
    context_length: int = 30,
    epoch_number=0,
    num_files_per_epoch=8,
):
    obss = []
    actions = []
    done_idx = []
    stepwise_returns = []
    previous_done = 0

    skill_dict = {
        # TODO: Change these based on our 4 skills
        "nav": 0,
        "pick_offset": 3,
        
        "open_cab": 5,
        "open_fridge": 5,
        "reset_arm": -1,
        "wait": -1,

        "pick": 1,
        "place": 2,
        "nav_to_pick_pos": 0,
        "nav_to_place_pos": 4,
    }


    '''
    NOW '', '', '', 'rel_resting_pos', '', '', 'rel_pick_pos_base', 'rel_place_pos_base', '', '', '', ''
    BEFORE '', '', 'relative_resting_position', '', '', '', '', '', '', '', ''

    NOW : BEFORE
    rel_resting_pos relative_resting_position
    robot_head_depth robot_head_depth
    robot_arm_depth robot_arm_depth
    is_holding is_holding
    rel_pick_pos_ee obj_start_sensor
    rel_place_pos_ee obj_goal_sensor
    rel_pick_pos_base_polar obj_start_gps_compass
    rel_place_pos_base_polar obj_goal_gps_compass
    rob_qpos joint


    NOW action_to_save
    BEFORE skill, all_predicates
    '''

    # Load all files
    trajectory_dir = "../mixed-data"
    filenames = os.listdir(trajectory_dir)

    files_count = min(len(filenames), num_files_per_epoch)

    for file_num in range(files_count):
        file = filenames[
            ((num_files_per_epoch * epoch_number) + file_num) % files_count
        ]
        file_path = os.path.join(trajectory_dir, file)
        try:
            file = os.readlink(file_path)
        except Exception as e:
            pass

        if not os.path.exists(file_path):
            continue

        try:
            with open(file_path, 'rb') as f:
                dataset_raw = pickle.load(f)
            print("uploaded file ", file)
        except Exception as e:
            print("skip", e)
            continue

        for trajectory in dataset_raw.values():
            temp_obs = []
            temp_actions = []

            for i in range(trajectory['robot_head_depth'].shape[0]):

                skill = None
                for n, i in skill_dict.items():
                    if file.startswith(n):
                        skill = i

                assert skill is not None

                temp_obs.append({
                    "robot_head_depth": trajectory["robot_head_depth"][i, :],
                    "robot_arm_depth": trajectory["robot_arm_depth"][i, :],
                    "relative_resting_position": trajectory["rel_resting_pos"][i, :],
                    "obj_start_sensor": trajectory["rel_pick_pos_ee"][i, :],
                    "obj_goal_sensor": trajectory["rel_place_pos_ee"][i, :],
                    "obj_start_gps_compass": trajectory["rel_pick_pos_base_polar"][i, :],
                    "obj_goal_gps_compass": trajectory["rel_place_pos_base_polar"][i, :],
                    "joint": trajectory["rob_qpos"][i, :],
                    "is_holding": trajectory["is_holding"][i, :],
                    "skill": skill
                })
                action_to_save = trajectory["action_to_save"][i, :]

                current_step_action_transformer=torch.zeros(12)
                current_step_action_transformer[0:7]=torch.tensor(action_to_save[2:9])
                current_step_action_transformer[9]=torch.tensor(action_to_save[9]) 
                current_step_action_transformer[7:9]=torch.tensor(action_to_save[0:2]/3)

                temp_actions.append(current_step_action_transformer)

            # ======================== Add Missing Keys ========================
            if "all_predicates" not in temp_obs[0].keys():

                temp_missing_obs = torch.zeros((1, 47))
                for i in range(len(temp_obs)):
                    temp_obs[i]["all_predicates"] = temp_missing_obs[0, :35]

            temp_actions[:, 9] = 0  # np.array([1,0,0])
            temp_pick_action = np.stack(
                [temp_obs[i]["is_holding"] for i in range(len(temp_obs))]
            )
            change = temp_pick_action[1:-1] - temp_pick_action[:-2]
            
            ## ------ Set action based on change in holding or not
            ii = np.where(change < 0)[0]
            try:
                ii = np.concatenate(
                    [
                        np.arange(iii - 1, min(iii + 1, len(temp_actions) - 1))
                        for iii in ii
                    ]
                )
                temp_actions[ii, 9] = 1  # np.array([0,1,0])   ### release
            except:
                pass
            ii = np.where(change > 0)[0]
            try:
                ii = np.concatenate(
                    [
                        np.arange(iii - 1, min(iii + 1, len(temp_actions) - 1))
                        for iii in ii
                    ]
                )
                temp_actions[ii, 9] = 2  # np.array([0,0,1])  ### hold
            except:
                pass

            temp_obs = np.array(temp_obs)

            obss += [temp_obs]
            actions += [temp_actions]
            previous_done += len(temp_actions)
            done_idx += [[previous_done]]

    actions = np.concatenate(actions)
    obss = np.concatenate(obss)
    stepwise_returns = np.concatenate(stepwise_returns)
    done_idxs = np.concatenate(done_idxs)

    rtg, timesteps = _timesteps_rtg(done_idxs, stepwise_returns)
    if verbose:
        logger.info(
            "In this load, max rtg is {}, max timestep is {}. ".format(
                rtg.max().round(2), timesteps.max()
            )
        )

    actions = torch.from_numpy(actions).to(torch.float32)

    rtg = torch.from_numpy(rtg).to(torch.float32)
    timesteps = torch.from_numpy(timesteps).to(torch.int64)
    done_idxs = torch.from_numpy(done_idxs).to(torch.int64)

    return obss, actions, done_idxs, rtg, timesteps


def read_dataset(
    config: Config,
    verbose: bool,
    rng: np.random.Generator,
    context_length: int = 30,
    epoch_number=0,
    num_files_per_epoch=8,
):
    obss = []
    actions = []
    done_idxs = []
    stepwise_returns = []

    skill_dict = {
        "nav": 0,
        "pick": 1,
        "pick_offset": 3,
        "place": 2,
        "open_cab": 5,
        "open_fridge": 5,
        "reset_arm": -1,
        "wait": -1,
    }

    paths = config.trajectory_dir
    dataset_size = config.dataset_size
    if not isinstance(paths, list):
        paths = [paths]
    filenames = []
    for path in paths:
        if dataset_size != -1:
            filenames_folder = os.listdir(path)[:dataset_size]
        else:
            filenames_folder = os.listdir(path)
        filenames_folder = [
            os.path.join(path, filenames_folder[i])
            for i in range(len(filenames_folder))
        ]
        filenames.extend(filenames_folder)

    if verbose:
        logger.info("Trajectory Files: {}".format(filenames))

    transitions_per_buffer = np.zeros(len(filenames), dtype=int)
    num_trajectories = 0
    previous_done = 0
    # while len(obss) < config.files_per_load:
    print("len of filenames == ", len(filenames))
    for file_num in range(num_files_per_epoch):

        file = filenames[
            ((num_files_per_epoch * epoch_number) + file_num) % len(filenames)
        ]

        try:
            file = os.readlink(file)
        except Exception as e:
            pass
        if os.path.exists(file):
            import time

            s = time.perf_counter()
            try:
                dataset_raw = torch.load(
                    file, map_location=torch.device("cpu")
                )
                print("uploaded file ", file)
            except Exception as e:
                print("skip", e)
                continue

            temp_obs = np.array(dataset_raw["obs"])
            temp_actions = torch.stack(dataset_raw["actions"])
            temp_actions = temp_actions.numpy()[:, :12]
            temp_stepwise_returns = torch.cat(
                dataset_raw["rewards"]
            ).numpy()
            temp_dones = torch.cat(dataset_raw["masks"]).numpy()
            temp_infos = np.array(dataset_raw["infos"])

            # ==================== Categorize Gripper Action ===================
            # categorize gripper action into a one-time "status change"
            # action to prevent label imbalance.
            temp_actions = np.clip(temp_actions, -1, 1)

            #  temp_actions[:, 10] = 0   ### i modified the actions to be similar to the paper (7D arm, 2D base, 3D cateogircal gripper), for the target dataset i use the one hot encoded
            temp_actions[:, 9] = 0  # np.array([1,0,0])
            temp_pick_action = np.stack(
                [temp_obs[i]["is_holding"] for i in range(len(temp_obs))]
            )
            change = temp_pick_action[1:-1] - temp_pick_action[:-2]
            
            ## ------ Set action based on change in holding or not
            ii = np.where(change < 0)[0]
            try:
                ii = np.concatenate(
                    [
                        np.arange(iii - 1, min(iii + 1, len(temp_actions) - 1))
                        for iii in ii
                    ]
                )
                temp_actions[ii, 9] = 1  # np.array([0,1,0])   ### release
            except:
                pass
            ii = np.where(change > 0)[0]
            try:
                ii = np.concatenate(
                    [
                        np.arange(iii - 1, min(iii + 1, len(temp_actions) - 1))
                        for iii in ii
                    ]
                )
                temp_actions[ii, 9] = 2  # np.array([0,0,1])  ### hold
            except:
                pass

            # ==================== Planner Targets ==================
            try:
                #   print("len(temp_obs) == " , len(temp_obs))
                #  print("skill_dict[temp_infos[i][skill]] == " , skill_dict[temp_infos[0]["skill"]])

                for i in range(len(temp_obs)):

                    temp_obs[i]["skill"] = skill_dict[temp_infos[i]["skill"]]
                    #  print("temp_infos[i][skill] ==  " , temp_infos[i]["skill"])
                    # print("skill_dict[temp_infos[i][skill]] == " , skill_dict[temp_infos[i]["skill"]])

                    # replace hard-coded skills with skill before it
                    if temp_obs[i]["skill"] == -1:
                        #    temp_obs[i]["skill"]=6

                        if temp_obs[i - 1]["skill"] != 5:
                            temp_obs[i]["skill"] = temp_obs[i - 1]["skill"]
                        else:
                            temp_obs[i]["skill"] = 3

                    # separate nav_to_start and nav_to_goal
                    if (
                        temp_obs[i]["skill"] == 0
                        and temp_obs[i]["is_holding"] == 1
                    ):
                        temp_obs[i]["skill"] = 4  ### nav to place position

                    if temp_obs[i]["skill"] == 4 or temp_obs[i]["skill"] == 0:
                        temp_actions[i, :7] = 0
                    # print("temp_actions shape == " , temp_actions.shape)
                #    print("i == " , i)

                #    print("skill == " , temp_obs[i]["skill"])
                #   input()

                ### the skill targets do not include the reset arm skill, instead if the previous skill was open (cab/fridge) then the reset arm skill will be replaced with the pick offset skill,
                ### else the reset arm task will be replaced with the skill previous skill
                ### finally there are reset arm skill with index -1

                ### all predicates are receptacle one hot vector and intially they are 35D vector
                # print("temp_actions shape == " , temp_actions.shape)

            except:
                print("in the except")
                input()

                continue

            # ======================== Add Missing Keys ========================
            if "all_predicates" not in temp_obs[0].keys():

                temp_missing_obs = torch.zeros((1, 47))
                for i in range(len(temp_obs)):
                    temp_obs[i]["all_predicates"] = temp_missing_obs[0, :35]

            # delete hacks used in expert
            if "abs_obj_start_sensor" in temp_obs[0].keys():
                for i in range(len(temp_obs)):
                    try:
                        temp_obs[i].pop(
                            "abs_obj_start_sensor"
                        )  ## .pop() removes an item from the list
                        temp_obs[i].pop("ee_pos")
                        temp_obs[i].pop("obj_start_offset_sensor")
                        temp_obs[i].pop("obj_goal_pos_sensor")
                    except KeyError:
                        pass

            obss += [temp_obs]
            actions += [temp_actions]
            previous_done += len(temp_actions)
            done_idxs += [[previous_done]]
            stepwise_returns += [temp_stepwise_returns]

    actions = np.concatenate(actions)
    obss = np.concatenate(obss)  # .tolist()
    stepwise_returns = np.concatenate(stepwise_returns)
    done_idxs = np.concatenate(done_idxs)

    rtg, timesteps = _timesteps_rtg(done_idxs, stepwise_returns)
    # print("timesteps == " , timesteps.shape)
    if verbose:
        logger.info(
            "In this load, max rtg is {}, max timestep is {}. ".format(
                rtg.max().round(2), timesteps.max()
            )
        )

    # obss = TensorDict.from_tree(default_collate(obss))

    actions = torch.from_numpy(actions).to(torch.float32)

    rtg = torch.from_numpy(rtg).to(torch.float32)
    timesteps = torch.from_numpy(timesteps).to(torch.int64)
    done_idxs = torch.from_numpy(done_idxs).to(torch.int64)

    return obss, actions, done_idxs, rtg, timesteps


@numba.jit(nopython=True, parallel=False)
def _timesteps_rtg(done_idxs, stepwise_returns):

    rtg = np.zeros_like(stepwise_returns)
    timesteps = np.zeros(len(stepwise_returns), dtype=np.int64)
    start_index = np.concatenate(
        (np.array([0], dtype=np.int64), done_idxs[:-1])
    )
    for i in numba.prange(len(done_idxs)):
        start = start_index[i]
        done = done_idxs[i]
        curr_traj_returns = stepwise_returns[start:done]

        for j in numba.prange(done - start):
            rtg[j + start] = np.sum(curr_traj_returns[j:])

        timesteps[start:done] = np.arange(done - start)
    return rtg, timesteps


def producer(
    config: Config,
    rng: np.random.Generator,
    deque: deque,
    verbose: bool,
    context_length: int = 30,
):
    import time

    while True:
        if len(deque) < config.queue_size:
            s = time.perf_counter()
            obss, actions, done_idxs, rtg, timesteps = read_dataset(
                config, verbose, rng, context_length
            )

            deque.append(read_dataset(config, verbose, rng, context_length))
            print(
                "dataset loaded, load time: ",
                time.perf_counter() - s,
                " seconds. ",
            )
        #  print(deque)
        else:
            time.sleep(1)
