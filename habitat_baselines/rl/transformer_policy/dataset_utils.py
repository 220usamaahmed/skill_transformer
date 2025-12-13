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


def read_dataset(
    config: Config,
    verbose: bool,
    rng: np.random.Generator,
    context_length: int = 30,
    epoch_number=0,
    num_files_per_epoch=5,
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
    #while len(obss) < config.files_per_load:
    print("len of filenames == " , len(filenames))
    for file_num in range(num_files_per_epoch):

        file = filenames[((num_files_per_epoch*epoch_number)+file_num)%len(filenames)]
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
            
           # print("temp actions shape 1 == ",temp_actions.shape) 
           # temp_actions=temp_actions[::2 , :]
            #print("temp actions shape 2 == ",temp_actions.shape)
            #input()
            
            temp_actions = temp_actions.numpy()[:, :12]


            temp_stepwise_returns = torch.cat(dataset_raw["rewards"]).numpy() #.repeat_interleave(2).numpy()
            #### I doubled the size of the reward tensor due to errors in the rewards part of the dataset
            #print("temp_stepwise_returns shape == " , temp_stepwise_returns.shape)
            temp_dones = torch.cat(dataset_raw["masks"]).numpy()
            #print("temp_dones == " , temp_dones.shape)
            temp_infos = np.array(dataset_raw["infos"])
            #print("temp_infos shape == " , temp_infos.shape)
           # input()


            # ==================== Categorize Gripper Action ===================
            # categorize gripper action into a one-time "status change"
            # action to prevent label imbalance.
            temp_actions = np.clip(temp_actions, -1, 1)


          #  temp_actions[:, 10] = 0   ### i modified the actions to be similar to the paper (7D arm, 2D base, 3D cateogircal gripper), for the target dataset i use the one hot encoded 
            temp_actions[:, 9] = 0#np.array([1,0,0])
            temp_pick_action = np.stack(
                [temp_obs[i]["is_holding"] for i in range(len(temp_obs))]
            )
            change = temp_pick_action[1:-1] - temp_pick_action[:-2]
            ii = np.where(change < 0)[0]
            try:
                ii = np.concatenate(
                    [
                        np.arange(iii - 1, min(iii + 1, len(temp_actions) - 1))
                        for iii in ii
                    ]
                )
                temp_actions[ii, 9] = 1#np.array([0,1,0])   ### release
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
                temp_actions[ii, 9] = 2#np.array([0,0,1])  ### hold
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
                        temp_obs[i]["skill"] = 4    ### nav to place position 

                    if temp_obs[i]["skill"] == 4 or temp_obs[i]["skill"] == 0:
                        temp_actions[i, :7] = 0
                    #print("temp_actions shape == " , temp_actions.shape)
                #    print("i == " , i)
                        
                #    print("skill == " , temp_obs[i]["skill"])
                 #   input()


                    ### the skill targets do not include the reset arm skill, instead if the previous skill was open (cab/fridge) then the reset arm skill will be replaced with the pick offset skill,
                    ### else the reset arm task will be replaced with the skill previous skill 
                    ### finally there are reset arm skill with index -1
                    
                    ### all predicates are receptacle one hot vector and intially they are 35D vector
                #print("temp_actions shape == " , temp_actions.shape)
                    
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
                        temp_obs[i].pop("abs_obj_start_sensor")  ## .pop() removes an item from the list
                        temp_obs[i].pop("ee_pos")
                        temp_obs[i].pop("obj_start_offset_sensor")
                        temp_obs[i].pop("obj_goal_pos_sensor")
                    except KeyError:
                        pass

            obss += [temp_obs]
          #  print("obss == " , obss)
            
           # input()
            
            actions += [temp_actions]
         #   print("single file actions shape == " , temp_actions.shape)
          #  input()
            previous_done += len(temp_actions)
            done_idxs += [ [previous_done]]
            
          #  print("done_idxs == " , done_idxs)
            

            stepwise_returns += [temp_stepwise_returns]

    actions = np.concatenate(actions)

    obss = np.concatenate(obss)#.tolist()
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







    
    #obss = TensorDict.from_tree(default_collate(obss))


    actions = torch.from_numpy(actions).to(torch.float32)


    rtg = torch.from_numpy(rtg).to(torch.float32)
    timesteps = torch.from_numpy(timesteps).to(torch.int64)
    done_idxs=torch.from_numpy(done_idxs).to(torch.int64)
    

    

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
            obss, actions, done_idxs, rtg, timesteps=read_dataset(config, verbose, rng, context_length)
            
            deque.append(read_dataset(config, verbose, rng, context_length))
            print(
                "dataset loaded, load time: ",
                time.perf_counter() - s,
                " seconds. ",
            )
          #  print(deque)
        else:
            time.sleep(1)
