# Policy gradient and actor-critic agents

from .. import base, utils

from torch.distributions import Categorical

class AC-PPO(base.BaseActor, base.BaseLearner, base.BaseExplorer, nn.Module):
    """Actor-critic variant of PPO"""
    def __init__(self, env, args):
        self.action_n = int(env.action_spec().maximum + 1)
        self.discount = args.discount

        # Agent definition
        self.horizon = args.horizon
        self.epochs = args.epochs
        self.gae = args.gae_coeff
        self.entropy = args.entropy_bonus
        self.build_ac()
        self.eval()
        num_processes = 1  # TODO ?
        obs_shape = env.observation_spec()
        action_shape = 1  # always discrete
        recurrent_hidden_state_size = 1  # no recurrence yet
        self.rollouts = utils.RolloutStorage(self.horizon,
                                             num_processes,
                                             obs_shape,
                                             action_shape,
                                             recurrent_hidden_state_size)

    def act(self, state):
        state_board = torch.tensor(state['board'].flatten(),
                                        requires_grad=False,
                                        dtype=torch.float32,
                                        device=self.device).view(1, -1)
        p, _ = self.forward(state_board)
        return p.argmax(-1)

    def act_explore(self, state):
        policy = self.policy(state)
        return policy.sample().item()

    def policy(self, state):
        state_board = torch.tensor(state['board'].flatten(),
                                        requires_grad=False,
                                        dtype=torch.float32,
                                        device=self.device).view(1, -1)
        prepolicy, _ = self.forward(state_board)
        return Categorical(logits=prepolicy)

    def learn(self, state, action, reward, successor):
        # TODO
        raise NotImplementedError

    def build_ac(self):
        first = nn.Sequential(nn.Linear(n_input, n_hidden), nn.ReLU())
        hidden = nn.Sequential(*tuple(nn.Sequential(nn.Linear(n_hidden, n_hidden), nn.ReLU()) for _ in range(n_layers - 1)))
        self.network = nn.Sequential(first, hidden)
        self.actor = nn.Linear(n_hidden, int(self.action_n))
        self.critic = nn.Linear(n_hidden, 1)

    def forward(self, x):
        x = self.network(x)
        a = self.actor(x)
        c = self.critic(x)
        return a, c
