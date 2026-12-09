libtron.so: engine/G.c engine/game.h engine/utils.c engine/utils.h engine/evaluation.c engine/evaluation.h agents/space.c agents/space.h agents/territory.c agents/territory.h agents/territory_articulation.c agents/territory_articulation.h agents/territory_chambers.c agents/territory_chambers.h agents/chambers_edges_parity.c agents/chambers_edges_parity.h agents/minimax/minimax.c agents/minimax/minimax.h agents/minimax/search_model.h agents/minimax/opponents.h agents/minimax/eval_core.h agents/minimax/evaluate.h agents/minimax/search.h agents/minimax/fill.h
	gcc -O3 -shared -fPIC engine/G.c engine/utils.c engine/evaluation.c agents/space.c agents/territory.c agents/territory_articulation.c agents/territory_chambers.c agents/chambers_edges_parity.c agents/minimax/minimax.c -o libtron.so

.PHONY: test
test: tests/test_model tests/test_opponents tests/test_eval tests/test_evaluate tests/test_search tests/test_fill
	./tests/test_model
	./tests/test_opponents
	./tests/test_eval
	./tests/test_evaluate
	./tests/test_search
	./tests/test_fill

tests/G_test.o: engine/G.c engine/game.h
	gcc -O2 -c -Dmain=g_main_ engine/G.c -o tests/G_test.o

tests/test_model: tests/test_model.c agents/minimax/search_model.h tests/G_test.o engine/utils.c engine/game.h
	gcc -O2 -Wall -Wextra -o tests/test_model tests/test_model.c tests/G_test.o engine/utils.c

tests/test_eval: tests/test_eval.c tests/test_util.h agents/minimax/eval_core.h agents/minimax/search_model.h tests/G_test.o engine/utils.c engine/evaluation.c
	gcc -O2 -Wall -Wextra -o tests/test_eval tests/test_eval.c tests/G_test.o engine/utils.c engine/evaluation.c

tests/test_opponents: tests/test_opponents.c agents/minimax/opponents.h agents/minimax/search_model.h
	gcc -O2 -Wall -Wextra -o tests/test_opponents tests/test_opponents.c

tests/test_evaluate: tests/test_evaluate.c tests/test_util.h agents/minimax/evaluate.h agents/minimax/eval_core.h agents/minimax/opponents.h agents/minimax/search_model.h tests/G_test.o engine/utils.c
	gcc -O2 -Wall -Wextra -o tests/test_evaluate tests/test_evaluate.c tests/G_test.o engine/utils.c

tests/test_search: tests/test_search.c tests/test_util.h agents/minimax/search.h agents/minimax/evaluate.h agents/minimax/eval_core.h agents/minimax/opponents.h agents/minimax/search_model.h tests/G_test.o
	gcc -O2 -Wall -Wextra -o tests/test_search tests/test_search.c tests/G_test.o

tests/bench_fill: tests/bench_fill.c tests/test_util.h agents/minimax/fill.h agents/minimax/opponents.h agents/minimax/search_model.h agents/chambers_edges_parity.c tests/G_test.o
	gcc -O2 -Wall -Wextra -o tests/bench_fill tests/bench_fill.c tests/G_test.o engine/utils.c engine/evaluation.c agents/chambers_edges_parity.c

tests/test_fill: tests/test_fill.c tests/test_util.h agents/minimax/fill.h agents/chambers_edges_parity.c tests/G_test.o
	gcc -O2 -Wall -Wextra -o tests/test_fill tests/test_fill.c tests/G_test.o engine/utils.c engine/evaluation.c agents/chambers_edges_parity.c