#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdint.h>
#include <time.h>
typedef struct { const uint64_t *buf; size_t n; size_t start; size_t end; uint64_t sum; } Arg;
static void *worker(void *p) { Arg *a = p; uint64_t s0=0,s1=0,s2=0,s3=0; const uint64_t *b=a->buf; for(size_t i=a->start;i<a->end;i+=4){s0+=b[i];s1+=b[i+1];s2+=b[i+2];s3+=b[i+3];} a->sum=s0+s1+s2+s3; return NULL; }
static double now(void){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  size_t bytes = 8UL<<30; size_t n = bytes/8;
  uint64_t *buf; if(posix_memalign((void**)&buf, 2<<20, bytes)){perror("alloc");return 1;}
  memset(buf, 1, bytes);
  int counts[]={1,2,4,8,16};
  for(int c=0;c<5;c++){
    int nt=counts[c]; pthread_t th[32]; Arg args[32];
    for(int i=0;i<nt;i++){args[i]=(Arg){buf,n,n*i/nt,n*(i+1)/nt,0}; pthread_create(&th[i],NULL,worker,&args[i]);}
    double t0=now(); uint64_t chk=0;
    for(int i=0;i<nt;i++){pthread_join(th[i],NULL); chk^=args[i].sum;}
    double dt=now()-t0; printf("%2d threads: %.1f GB/s (sum %llu)\n",nt,bytes/dt/1e9,(unsigned long long)chk);
  }
  return 0;
}
