#include<stdio.h>
#include<stdlib.h>
#include<time.h>

#include "game.h"

int dirx[] = {0,-1,0,1};    // -1 = turn left, +1 = turn right
int diry[] = {1,0,-1,0};    // 0 is down

char dir_char[] = "v<^>";

ui used_bits = (1<<18)-1;

void display(State *S){
    //printf("\x1b[u");
    char grid[129*128+1];
    for (int i=0;i<128;i++){
        for (int j=0;j<128;j++){
            grid[i*129+j]=S->board[i][j]?'#':'.';
        }
        grid[i*129+128] = '\n';
    }
    grid[129*128] = '\0';
    for (int i=0;i<MAX_P;i++){
        if (!(S->playern&1<<i)) continue;
        ui pl = S->players[i];
        grid[(pl&127)*129 + (pl>>8&127)] = dir_char[pl>>16];
        //printf("\x1b[u\x1b[A\x1b[%dB\x1b[%dC\x1b[D%c",(pl&127)+1,(pl>>8&127)+1,dir_char[pl>>16]);
    }
    printf("%s",grid);
}

void insert_player(State *S, int x, int y, int dir){ // x,y are 0-indexed, see above for dir (below the definition of state struct)
    for (int i=0;i<MAX_P;i++){
        if (S->playern&1<<i) continue;
        S->playern|=1<<i;
        S->players[i] = y | x<<8 | dir<<16;
        break;
    }
}
void insert_playern(State *S, int x, int y, int dir, int n){ //n is 0 indexed
    S->playern|=1<<n;
    S->players[n] = y | x<<8 | dir<<16;
}

void init_state(State *S){
    for (int i=0;i<128;i++) for (int j=0;j<128;j++) S->board[i][j] = 0;
    S->playern = 0;
}

void state_setup(State *S){
    for (int i=0;i<MAX_P;i++){
        if (S->playern&1<<i){
            ui t = S->players[i];
            S->board[t&127][t>>8&127] = 1;
        }
    }
}

//small optimization idea: swap around the players when some lose to reduce the amount of operations needed

static int valid_size(ui size) {
  return size == 32 || size == 64 || size == 128;
}

static void move_xy_on_board(ui y, ui x, ui dir, ui size, ui *ny, ui *nx) {
  *nx = (x + dirx[dir]) & (size - 1);
  *ny = (y + diry[dir]) & (size - 1);
}

void move_xy(ui y, ui x, ui dir, ui *ny, ui *nx) {
  move_xy_on_board(y, x, dir, 128, ny, nx);
}

int move_xy_size(ui y, ui x, ui dir, ui size, ui *ny, ui *nx) {
  if (!valid_size(size) || y >= size || x >= size || dir >= 4 || !ny || !nx)
    return -1;
  move_xy_on_board(y, x, dir, size, ny, nx);
  return 0;
}

static void advance_on_board(State* S, ui size) {
    for (int i=0;i<MAX_P;i++){
        if (!(S->playern&1<<i)) continue;
        ui* t = &S->players[i];
        int dir = *t>>16;
        ui ny,nx;
        move_xy_on_board(*t&127,*t>>8&127,dir,size,&ny,&nx);
	*t= ny + (nx<<8) + (dir<<16);
        if (S->board[ny][nx]) S->playern-=1<<i;
        S->board[ny][nx]++;
    }
    for (int i=0;i<MAX_P;i++){
	    if (!(S->playern&1<<i)) continue;
	    if (S->board[S->players[i]&127][S->players[i]>>8&127]>=2) S->playern-=1<<i;
    }
}

void state_advance(State* S) {
  advance_on_board(S, 128);
}

int state_advance_size(State* S, ui size) {
  if (!S || !valid_size(size) || (S->playern >> MAX_P))
    return -1;
  for (int i = 0; i < MAX_P; i++) {
    if (!(S->playern & (1u << i)))
      continue;
    ui player = S->players[i];
    if ((player & 127) >= size || ((player >> 8) & 127) >= size || (player >> 16) >= 4)
      return -1;
  }
  advance_on_board(S, size);
  return 0;
}

int popcount(int n){  //useless because there is __builtin_popcount
    int c=0;
    while (n){
        n-=n&-n;
        c++;
    }
    return c;
}

void random_move_all(State* S){     //It's easy to implement a bitmask for only the players we want to act on, just do S->playern&mask on the second line
    for (int i=0;i<MAX_P;i++){
        if (!(S->playern&1<<i)) continue;   
        ui r = rand()&5;
        ui t = S->players[i],t0,t1=r>>1;
        ui y=t&127, x=t>>8&127, dir=t>>16,ny,nx;
        ui ndir = (dir+t1+3)&3;
	move_xy(y,x,ndir,&ny,&nx);
        if (S->board[ny][nx]){
            t0 = r&1;
            t0 += t0>=t1;
            ndir = (dir+ t0+3)&3;
	    move_xy(y,x,ndir,&ny,&nx);
            if (S->board[ny][nx]){
                ndir = (dir+(t0^t1^3)+3)&3;
            }
        }
        S->players[i] ^= (dir^ndir)<<16;
    }
}


int main(){
    printf("\n\x1b[s");
    srand(time(0));
    State Main;
    init_state(&Main);
    insert_player(&Main,0,0,0);
    insert_player(&Main,127,127,2);
    insert_player(&Main,0,127,1);
    insert_player(&Main,127,0,3);
    state_setup(&Main);
    display(&Main);
    while (__builtin_popcount(Main.playern)>0){
        random_move_all(&Main);
        state_advance(&Main);
        //display(&Main);
	//sleep(1);
    }
    display(&Main);
    /*
    int m;
    while (__builtin_popcount(Main.playern)>1){
        scanf("%d",&m);
        Main.players[0]=(Main.players[0]+(m-2)*(1<<16))&used_bits;
        state_advance(&Main);
        display(&Main);
    }
    */
}
