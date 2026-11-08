libtron.so: G.c utils.c utils.h evaluation.c evaluation.h
	gcc -O3 -shared -fPIC G.c utils.c evaluation.c -o libtron.so
