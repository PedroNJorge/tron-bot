libtron.so: engine/G.c engine/game.h engine/utils.c engine/utils.h engine/evaluation.c engine/evaluation.h agents/space.c agents/space.h agents/territory.c agents/territory.h agents/territory_articulation.c agents/territory_articulation.h
	gcc -O3 -shared -fPIC engine/G.c engine/utils.c engine/evaluation.c agents/space.c agents/territory.c agents/territory_articulation.c -o libtron.so
