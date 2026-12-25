"""JR_JVALID=1: the valid-action list of the upstream JitRL driver.  Its evaluation.py (lines 116-119) adds one command to the
engine's list by hand (library):
    if 'technician' in ob.lower() and 'copier technician' not in ob.lower():
        if 'ask technician about gate' not in info['valid']:
            info['valid'].append('ask technician about gate')
ob = the reply to the last action; the driver keeps no cache, so the test is made at every step.  Here the same test adds the
same command to the list our agent is shown (info['valid'] and the prompt text info['reference']), so both agents read the
same list.  Nothing else changes: the command is not proposed, scored or recommended by any rule."""
ADDED = 'ask technician about gate'


def jitrl_valid(obs, info):
    """(info, added?)  info is copied when the command is added."""
    ob = (obs or '').lower()
    if 'technician' in ob and 'copier technician' not in ob and info.get('valid') is not None and ADDED not in info['valid']:
        info = dict(info)
        info['valid'] = list(info['valid']) + [ADDED]
        head = info['reference'].split('\n', 1)[0]
        info['reference'] = head + '\n' + ', '.join(info['valid'])
        return info, True
    return info, False


def wrap(env, counter):
    _reset, _step = env.reset, env.step

    def reset():
        obs, info = _reset()
        info, hit = jitrl_valid(obs, info)
        counter['n'] += hit
        return obs, info

    def step(action):
        obs, reward, done, info = _step(action)
        if not done:
            info, hit = jitrl_valid(obs, info)
            counter['n'] += hit
        return obs, reward, done, info
    env.reset, env.step = reset, step
    return env
