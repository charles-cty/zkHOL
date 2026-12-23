#include "maybesandbox.h"

#include <sys/types.h>
#include <sys/resource.h>

#ifdef SECCOMP
#include <fcntl.h>
#include <sys/mman.h>
#include <seccomp.h>
#endif

static void maybesandbox_setrlimit(void)
{
#ifdef RLIM_INFINITY
  struct rlimit r;
  r.rlim_cur = 0;
  r.rlim_max = 0;
#ifdef RLIMIT_NOFILE
  setrlimit(RLIMIT_NOFILE,&r);
#endif
#ifdef RLIMIT_NPROC
  setrlimit(RLIMIT_NPROC,&r);
#endif
#ifdef RLIMIT_CORE
  setrlimit(RLIMIT_CORE,&r);
#endif
#endif
}

static void maybesandbox_seccomp(void)
{
#ifdef SECCOMP
  scmp_filter_ctx sec = seccomp_init(SCMP_ACT_KILL);
  if (!sec) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(exit),0) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(exit_group),0) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(close),0) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(fstat),0) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(fcntl),1,SCMP_A1_32(SCMP_CMP_EQ,F_GETFL)) != 0) abort();
  if (0) { // XXX: have option to enable this restriction
    if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(read),1,SCMP_A0(SCMP_CMP_EQ,0)) != 0) abort();
    if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(write),1,SCMP_A0(SCMP_CMP_EQ,1)) != 0) abort();
    if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(write),1,SCMP_A0(SCMP_CMP_EQ,2)) != 0) abort();
  } else {
    if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(read),0) != 0) abort();
    if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(readv),0) != 0) abort();
    if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(write),0) != 0) abort();
    if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(writev),0) != 0) abort();
  }
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(getrandom),0) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(brk),0) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(mmap),1,SCMP_A4_32(SCMP_CMP_EQ,-1)) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(mmap),1,SCMP_A3_32(SCMP_CMP_MASKED_EQ,MAP_ANONYMOUS,MAP_ANONYMOUS)) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(mremap),0) != 0) abort();
  if (seccomp_rule_add(sec,SCMP_ACT_ALLOW,SCMP_SYS(munmap),0) != 0) abort();
  if (seccomp_load(sec) != 0) abort();
  seccomp_release(sec);
#endif
}

void maybesandbox(void)
{
  maybesandbox_setrlimit();
  maybesandbox_seccomp();
}
