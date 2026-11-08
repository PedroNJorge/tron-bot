libtron.so: G.c utils.c utils.h
	gcc -O3 -shared -fPIC G.c utils.c -o libtron.so
