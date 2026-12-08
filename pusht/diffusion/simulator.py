"""PushT state recording and exact replay checks shared by evaluation and training."""

import hashlib


def physical_state(env, observation):
    base = env.unwrapped
    radius = next(iter(base.agent.shapes)).radius
    gap = min(shape.point_query(base.agent.position).distance - radius for shape in base.block.shapes)
    shapes = sorted(base.block.shapes, key=lambda shape: tuple(tuple(v) for v in shape.get_vertices()))
    vertices = [list(shape.body.local_to_world(v))
                for shape in shapes for v in shape.get_vertices()]
    return {
        "pusher_pos": list(base.agent.position), "pusher_velocity": list(base.agent.velocity),
        "block_pos": list(base.block.position), "block_angle": float(base.block.angle),
        "block_velocity": list(base.block.velocity),
        "block_angular_velocity": float(base.block.angular_velocity),
        "block_vertices": vertices, "pusher_block_gap": float(gap),
        "coverage": float(base._get_coverage()),
        "image_sha256": hashlib.sha256(observation["pixels"].tobytes()).hexdigest(),
    }


def states_match(a, b):
    """Geometry union order may change coverage's last bit; physics/pixels stay exact."""
    left, right = dict(a), dict(b)
    left_coverage, right_coverage = left.pop("coverage"), right.pop("coverage")
    return left == right and abs(left_coverage - right_coverage) <= 1e-12
