def make_action_dict(action, joints_order):
    return {j: a for j, a in zip(joints_order, action) if "antenna" not in j}
