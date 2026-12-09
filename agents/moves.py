DIRECTIONS = {"south": 0, "west": 1, "north": 2, "east": 3}


def possible_moves(position):
    direction = position[2]
    if isinstance(direction, str):
        direction = DIRECTIONS[direction]
    direction = int(direction)

    return (
        ("forward", direction),
        ("left", (direction - 1) % 4),
        ("right", (direction + 1) % 4),
    )
