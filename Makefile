libtron.so: G.c game.h utils.c utils.h evaluation.c evaluation.h agents/space.c agents/space.h agents/territory.c agents/territory.h
	gcc -O3 -shared -fPIC G.c utils.c evaluation.c agents/space.c agents/territory.c -o libtron.so
