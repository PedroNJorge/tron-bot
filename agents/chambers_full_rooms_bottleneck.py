"""Full Rooms with bottleneck interception."""

from agents.bottleneck import with_bottleneck
from agents.chambers_full_rooms import play as full_rooms_play

play = with_bottleneck(full_rooms_play)
