"""V4_FROZEN_CRITIC (Ibrahim, 29 Dec 2026, REQUEST_29dec.md): the corrected RL agent V4 in its Driver D form (scripts/r6b_rl.py,
r6b_critic_ppo_obj_rank) with ONE change: the critic is never refitted after its fine-tune on the eight shared start setups.

    original V4          actor learns after every batch     critic refitted after every batch
    ..._rank_frozen      actor never learns online          critic refitted after every batch   (the existing frozen-POLICY control)
    V4_FROZEN_CRITIC     actor learns after every batch     critic refitted once, on the start batch, then frozen

CriticSearch (dcsrl/critic_search.py) is imported unchanged. Its step() draws the candidates, ranks them with the critic, drives the
top eight, updates the actor from the measured rewards and then calls _update_critic(batch). Only that last call is overridden.
Random numbers: _update_critic seeds and uses torch's global generator (dcsrl.td3_search.finetune); step() draws candidates from the
search's own numpy generator and the actor update draws none, so skipping the refit changes no random stream that is used later.
The critic's parameters are hashed before and after every batch; any change stops the search."""
import hashlib
import json

import numpy as np
import torch

from dcsrl.critic_search import CriticSearch

VARIANT = 'V4_FROZEN_CRITIC'


def _sha(parts):
    h = hashlib.sha256()
    for name, arr in parts:
        a = np.ascontiguousarray(arr)
        h.update(f'{name}|{a.dtype.str}|{a.shape}|'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def module_sha(m):
    return _sha((k, v.detach().cpu().numpy()) for k, v in m.state_dict().items())


def critic_sha(ens):
    """All parameters of the five ensemble members, in order."""
    return _sha((f'{i}.{k}', v.detach().cpu().numpy()) for i, m in enumerate(ens.members) for k, v in m.state_dict().items())


def opt_sha(opt):
    st = opt.state_dict()
    parts = [(f'{pid}.{k}', v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
             for pid in sorted(st['state']) for k, v in sorted(st['state'][pid].items())]
    parts.append(('groups', np.frombuffer(json.dumps(st['param_groups'], sort_keys=True, default=str).encode(), dtype=np.uint8)))
    return _sha(parts)


def rng_sha(rng):
    return hashlib.sha256(json.dumps(rng.bit_generator.state, sort_keys=True, default=str).encode()).hexdigest()


def shas(s):
    """Fingerprint of everything that decides the next batch."""
    return {'critic': critic_sha(s.critic), 'actor': module_sha(s.policy), 'start_actor': module_sha(s.policy0), 'optimiser': opt_sha(s.opt),
            'numpy_rng': rng_sha(s.rng),
            'labels': hashlib.sha256(json.dumps(sorted(s.labels.items()), default=str).encode()).hexdigest(),
            'setups': hashlib.sha256(json.dumps(sorted(s.setups.items()), sort_keys=True, default=str).encode()).hexdigest(),
            'anchor': s.best()['key'], 'n_evals': s.n_driven}


class FrozenCriticSearch(CriticSearch):
    """See the module docstring."""
    frozen_sha = None

    def _update_critic(self, batch):
        if batch <= 1:                                  # the fine-tune on the eight shared start setups, exactly as in V4
            super()._update_critic(batch)
            self.frozen_sha = critic_sha(self.critic)
            self.freeze_log = [{'batch': int(batch), 'refit': True, 'critic_sha256': self.frozen_sha}]
            return
        self.freeze_log.append({'batch': int(batch), 'refit': False, 'critic_sha256': self._still_frozen(batch)})

    def _still_frozen(self, batch):
        now = critic_sha(self.critic)
        if self.frozen_sha is None or now != self.frozen_sha:
            raise RuntimeError(f'batch {batch}: the critic is not the frozen one ({now[:12]} against {str(self.frozen_sha)[:12]})')
        return now

    def step(self, batch):
        before = self._still_frozen(batch)
        lg = super().step(batch)
        lg['critic_sha256_before'], lg['critic_sha256_after'] = before, self._still_frozen(batch)
        return lg
