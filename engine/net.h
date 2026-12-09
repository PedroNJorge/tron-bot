#ifndef NET_H
#define NET_H

#include <stdint.h>

/*
 * The theta_0 network in plain C (same network as learning/model.py).
 * Weights come from tools/export_net.py. Holds scratch memory, so use one Net
 * per thread.
 */
typedef struct Net Net;

// NULL when the file is missing or does not match this network.
Net *net_load(const char *path);
void net_free(Net *net);

/*
 * Inputs are what tron_encode() (engine/encoder.h) produces.
 * logits are in the order forward, left, right.
 */
void net_forward(Net *net, const uint8_t occupied[2048], const int16_t heads[19],
                 const float features[16], float logits[3], float *value);

#endif
