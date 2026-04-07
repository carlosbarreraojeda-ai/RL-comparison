import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical
from torch.optim import Adam
import numpy as np


# RTG: Reward to go
class Rtg_Pg:

    def __init__(self,the_env=None):
        """
        if torch.cuda.is_available():
            print("CUDA is available.")
            print(f"Number of GPUs: {torch.cuda.device_count()}")
            print(f"Current GPU device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")
        else:
            print("CUDA is not available. Using CPU.")
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.the_env = the_env
        self.the_logit_net = None

    def set_env(self,the_env):
        self.the_env = the_env
        
    def mlp(self,sizes, activation=nn.Tanh, output_activation=nn.Identity):
        # Build a feedforward neural network. AKA a multy layer perceptron
        layers = []
        for j in range(len(sizes) - 1):
            act = activation if j < len(sizes) - 2 else output_activation
            layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
        return nn.Sequential(*layers)


    def reward_to_go(self,rews):
        n = len(rews)
        rtgs = np.zeros_like(rews)
        for i in reversed(range(n)):
            rtgs[i] = rews[i] + (rtgs[i + 1] if i + 1 < n else 0)
        return rtgs

    def get_policy(self,obs):
        assert self.the_logit_net is not None, "the logits net is None, the object needs to be initialized/trained"
        logits = self.the_logit_net(obs)
        return Categorical(logits=logits)

    def get_action(self, obs):
        # function samples actions based on probabilities computed from the logits.
        return self.get_policy(obs).sample().item()

        # for training policy

    def train_one_epoch(self, curf_epoch=0, epoch=0, plot=False, optimizer=None,
                        x_graph_values=None, y_graph_values=None, initial_port_value = 1000):

        batch_obs = []  # for observations
        batch_acts = []  # for actions
        batch_weights = []  # for reward-to-go weighting in policy gradient
        batch_rets = []  # for measuring episode returns
        batch_lens = []  # for measuring episode lengths
        if plot:
            x_graph_values = []
            y_graph_values = []

        # reset episode-specific variables
        obs, info = self.the_env.reset() # first obs comes from starting distribution
        #print(info)
        ep_rews = []  # list for rewards accrued throughout ep

        # make function to compute action distribution
        def loss(obs, act, weights):
            logp = self.get_policy(obs).log_prob(act)
            # 1/|D| ΣΣ ∇logπ(a|s) * R^ The loss function is an expectation and can be estimate with a mean
            return torch.mean(-(logp * weights))

        # collect experience by acting in the environment with current policy
        while True:
            batch_obs.append(obs.copy())
            act = self.get_action(torch.as_tensor(obs).to(self.device))
            obs, rew, done, truncate, info = self.the_env.step(act)
            batch_acts.append(act)
            ep_rews.append(rew)

            if plot and curf_epoch == epoch:
                x_graph_values.append(info['date'])
                y_graph_values.append(info['portfolio_valuation'] / initial_port_value)

            if done or truncate:
                # if episode is over, record info about episode
                ep_ret, ep_len = sum(ep_rews), len(ep_rews)
                batch_rets.append(ep_ret)
                batch_lens.append(ep_len)

                # the weight for each logprob(a_t|s_t) is reward-to-go from t
                batch_weights += list(self.reward_to_go(ep_rews))
                break

        if optimizer is not None:
            # take a single policy gradient update step
            optimizer.zero_grad()
            batch_loss = loss(obs=torch.as_tensor(np.array(batch_obs), dtype=torch.float32).to(self.device),
                                  act=torch.as_tensor(np.array(batch_acts), dtype=torch.int32).to(self.device),
                                  weights=torch.as_tensor(np.array(batch_weights), dtype=torch.float32).to(self.device)
                                  )
            batch_loss.backward()
            optimizer.step()
        return batch_rets, batch_lens, x_graph_values, y_graph_values


    def train(self,hidden_sizes=[32], lr=1e-2,
              epochs=50, plot=False, initial_port_value = 1000):

        obs_dim = self.the_env.observation_space.shape[0]
        n_acts = self.the_env.action_space.n
        # make core of policy network
        self.the_logit_net = self.mlp(sizes=[obs_dim] + hidden_sizes + [n_acts]).to(self.device)

        x_graph_values = None
        y_graph_values = None
        # make optimizer
        optimizer = Adam(self.the_logit_net.parameters(), lr=lr)

        # training loop
        for curr_epoch in range(epochs):
            batch_rets, batch_lens,x_graph_values, y_graph_values= self.train_one_epoch(curr_epoch,epoch=epochs-1,plot=plot,optimizer=optimizer,initial_port_value=initial_port_value)
            #print('epoch: %3d \t  return: %.3f \t ep_len: %.3f' %
             #     (curr_epoch, np.mean(batch_rets), np.mean(batch_lens)))

        return x_graph_values, y_graph_values

    def predict(self,the_env,initial_port_value = 1000,plot=False):
        """
        need to figure out how to implement during production. how will step calculate an actual action ?
        """
        self.set_env(the_env)
        _, _,x_graph_values, y_graph_values = self.train_one_epoch(plot=plot,initial_port_value=initial_port_value)
        return x_graph_values, y_graph_values
