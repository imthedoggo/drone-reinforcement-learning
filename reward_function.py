# def calculate_reward(state, action, next_state):
#     reward = 0
#
#     # Pure sparse rewards (only +200 at completion) are technically sufficient but slow to learn
#     # Dense rewards speed up learning but can create local optima if poorly designed
#
#     # 1. SPARSE REWARDS (Task completion)
#     if just_picked_up_object(state, next_state):
#         reward += 100  # Major positive reward
#
#     if just_dropped_at_base(state, next_state):
#         reward += 200  # Mission complete
#
#     # 2. DENSE REWARDS (Shaping - guides learning)
#     if state.status == "searching":
#         # Reward getting closer to object
#         old_dist = distance(state.drone_pos, state.object_pos)
#         new_dist = distance(next_state.drone_pos, state.object_pos)
#         reward += (old_dist - new_dist) * 1.0  # Scale factor
#
#     elif state.status == "returning":
#         # Reward getting closer to base
#         old_dist = distance(state.drone_pos, state.base_pos)
#         new_dist = distance(next_state.drone_pos, state.base_pos)
#         reward += (old_dist - new_dist) * 1.0
#
#     # 3. PENALTIES
#     reward -= 0.1  # Small step penalty (encourages efficiency)
#
#     if collision(next_state):
#         reward -= 50  # Hit wall or obstacle
#
#     if out_of_bounds(next_state):
#         reward -= 100  # Left valid area
#
#     if action == "pick_up" and not near_object(state):
#         reward -= 10  # Invalid action penalty
#
#     return reward