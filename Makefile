libtron.so: $(wildcard engine/*.h engine/*.c agents/*.c agents/*.h)
	gcc -O3 -shared -fPIC $(wildcard engine/*.c agents/*.c) -o libtron.so -lm
