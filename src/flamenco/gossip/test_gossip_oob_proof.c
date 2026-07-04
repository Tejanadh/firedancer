#include "../../util/fd_util.h"
#include "../../ballet/txn/fd_compact_u16.h"
#include "fd_gossip_message.h"

#include <stdio.h>
#include <string.h>

/* Proof harness: can any <=1232-byte PUSH/PULL_RESPONSE packet reach
   loop index i=17 in deser_pull_response / deser_push (first OOB write)? */

static void
w_u32( uchar * buf, ulong * off, uint v ) {
  FD_STORE( uint, buf+*off, v );
  *off += 4UL;
}

static void
w_u64( uchar * buf, ulong * off, ulong v ) {
  FD_STORE( ulong, buf+*off, v );
  *off += 8UL;
}

static void
w_u16( uchar * buf, ulong * off, ushort v ) {
  FD_STORE( ushort, buf+*off, v );
  *off += 2UL;
}

static void
w_u8( uchar * buf, ulong * off, uchar v ) {
  buf[ (*off)++ ] = v;
}

static void
w_bytes( uchar * buf, ulong * off, void const * src, ulong n ) {
  fd_memcpy( buf+*off, src, n );
  *off += n;
}

static void
w_u16_varint( uchar * buf, ulong * off, ushort v ) {
  ulong n = fd_cu16_enc( v, buf+*off );
  FD_TEST( n );
  *off += n;
}

static void
w_u64_varint( uchar * buf, ulong * off, ulong v ) {
  uchar tmp[ 10 ];
  ulong n = 0UL;
  do {
    uchar byte = (uchar)(v & 0x7FUL);
    v >>= 7;
    if( v ) byte |= 0x80U;
    tmp[ n++ ] = byte;
  } while( v );
  w_bytes( buf, off, tmp, n );
}

static ulong
append_epoch_slots_min( uchar * buf, ulong * off ) {
  ulong start = *off;
  uchar sig[64] = {0};
  uchar origin[32] = {0};
  w_bytes( buf, off, sig, 64UL );
  w_u32( buf, off, FD_GOSSIP_VALUE_EPOCH_SLOTS );
  w_u8( buf, off, 0 );
  w_bytes( buf, off, origin, 32UL );
  w_u64( buf, off, 0UL );        /* slots_len */
  w_u64( buf, off, 1000000UL );  /* wallclock */
  return *off - start;
}

static ulong
append_duplicate_shred_min( uchar * buf, ulong * off ) {
  ulong start = *off;
  uchar sig[64] = {0};
  uchar origin[32] = {0};
  w_bytes( buf, off, sig, 64UL );
  w_u32( buf, off, FD_GOSSIP_VALUE_DUPLICATE_SHRED );
  w_u16( buf, off, 0 );
  w_bytes( buf, off, origin, 32UL );
  w_u64( buf, off, 1000000UL );  /* wallclock */
  w_u64( buf, off, 1UL );        /* slot */
  w_bytes( buf, off, sig, 5UL ); /* unused + shred type */
  w_u8( buf, off, 1 );           /* num_chunks */
  w_u8( buf, off, 0 );           /* chunk_index */
  w_u64( buf, off, 0UL );        /* chunk_len */
  return *off - start;
}

static ulong
append_lowest_slot_min( uchar * buf, ulong * off ) {
  ulong start = *off;
  uchar sig[64] = {0};
  uchar origin[32] = {0};
  w_bytes( buf, off, sig, 64UL );
  w_u32( buf, off, FD_GOSSIP_VALUE_LOWEST_SLOT );
  w_u8( buf, off, 0 );
  w_bytes( buf, off, origin, 32UL );
  w_u64( buf, off, 0UL );        /* root */
  w_u64( buf, off, 1UL );        /* lowest */
  w_u64( buf, off, 0UL );        /* slots_len */
  w_u64( buf, off, 0UL );        /* stash_len */
  w_u64( buf, off, 1000000UL );  /* wallclock */
  return *off - start;
}

static ulong
append_restart_heaviest_fork_min( uchar * buf, ulong * off ) {
  ulong start = *off;
  uchar sig[64] = {0};
  uchar origin[32] = {0};
  uchar hash[32] = {0};
  w_bytes( buf, off, sig, 64UL );
  w_u32( buf, off, FD_GOSSIP_VALUE_RESTART_HEAVIEST_FORK );
  w_bytes( buf, off, origin, 32UL );
  w_u64( buf, off, 1000000UL );  /* wallclock */
  w_u64( buf, off, 1UL );        /* last slot */
  w_bytes( buf, off, hash, 32UL );
  w_u64( buf, off, 0UL );        /* observed stake */
  w_u16( buf, off, 0 );          /* shred version */
  return *off - start;
}

static ulong
append_snapshot_hashes_min( uchar * buf, ulong * off ) {
  ulong start = *off;
  uchar sig[64] = {0};
  uchar origin[32] = {0};
  uchar hash[32] = {0};
  w_bytes( buf, off, sig, 64UL );
  w_u32( buf, off, FD_GOSSIP_VALUE_SNAPSHOT_HASHES );
  w_bytes( buf, off, origin, 32UL );
  w_u64( buf, off, 1UL );        /* full_slot */
  w_bytes( buf, off, hash, 32UL );
  w_u64( buf, off, 0UL );        /* incremental_len */
  w_u64( buf, off, 1000000UL );  /* wallclock */
  return *off - start;
}

static ulong
append_contact_info_min( uchar * buf, ulong * off ) {
  ulong start = *off;
  uchar sig[64] = {0};
  uchar origin[32] = {0};
  w_bytes( buf, off, sig, 64UL );
  w_u32( buf, off, FD_GOSSIP_VALUE_CONTACT_INFO );
  w_bytes( buf, off, origin, 32UL );
  w_u64_varint( buf, off, 1000000UL ); /* wallclock */
  w_u64( buf, off, 1000000UL );       /* outset */
  w_u16( buf, off, 0 );               /* shred_version */
  w_u16_varint( buf, off, 0 );        /* major */
  w_u16_varint( buf, off, 0 );        /* minor */
  w_u16_varint( buf, off, 0 );        /* patch */
  w_u32( buf, off, 0U );              /* commit */
  w_u32( buf, off, 0U );              /* feature_set */
  w_u16_varint( buf, off, 0 );        /* client */
  w_u16_varint( buf, off, 1U );       /* addrs_len */
  w_u32( buf, off, 0U );              /* ipv4 addr */
  w_u16_varint( buf, off, 1U );       /* sockets_len */
  w_u8( buf, off, FD_GOSSIP_CONTACT_INFO_SOCKET_GOSSIP );
  w_u8( buf, off, 0 );                /* addr index */
  w_u16_varint( buf, off, 8001U );    /* port offset */
  w_u16_varint( buf, off, 0U );       /* extensions_len */
  return *off - start;
}

typedef ulong (*append_crds_fn_t)( uchar * buf, ulong * off );

static struct {
  char const *      name;
  append_crds_fn_t  append;
  ulong             min_sz;
} crds_types[] = {
  { "epoch_slots",            append_epoch_slots_min,            0UL },
  { "duplicate_shred",        append_duplicate_shred_min,        0UL },
  { "lowest_slot",            append_lowest_slot_min,            0UL },
  { "restart_heaviest_fork",  append_restart_heaviest_fork_min,  0UL },
  { "snapshot_hashes",        append_snapshot_hashes_min,        0UL },
  { "contact_info",           append_contact_info_min,           0UL },
};

static ulong
max_successful_values( fd_gossip_message_t * msg ) {
  ulong n = 0UL;
  if( msg->tag==FD_GOSSIP_MESSAGE_PUSH ) {
    for( ulong i=0UL; i<FD_GOSSIP_MESSAGE_MAX_CRDS; i++ ) {
      if( !msg->push->values[ i ].length ) break;
      n = i+1UL;
    }
    return n;
  }
  if( msg->tag==FD_GOSSIP_MESSAGE_PULL_RESPONSE ) {
    for( ulong i=0UL; i<FD_GOSSIP_MESSAGE_MAX_CRDS; i++ ) {
      if( !msg->pull_response->values[ i ].length ) break;
      n = i+1UL;
    }
    return n;
  }
  return 0UL;
}

static int
try_packet( uint                      msg_tag,
            ulong                     claimed_values_len,
            append_crds_fn_t          append_fn,
            ulong *                   out_max_values,
            ulong *                   out_packet_sz ) {
  uchar packet[ 1232 ];
  ulong off = 0UL;
  uchar from[ 32 ] = {0};

  memset( packet, 0, sizeof(packet) );
  w_u32( packet, &off, msg_tag );
  w_bytes( packet, &off, from, 32UL );
  w_u64( packet, &off, claimed_values_len );

  ulong count = 0UL;
  for(;;) {
    ulong before = off;
    ulong need = 117UL; /* upper bound on any minimal CRDS we append */
    if( before + need > 1232UL ) break;
    (void)append_fn( packet, &off );
    if( off > 1232UL ) {
      off = before;
      break;
    }
    count++;
  }

  fd_gossip_message_t msg[ 1 ];
  memset( msg, 0, sizeof(msg) );

  int ok = fd_gossip_message_deserialize( msg, packet, off );
  ulong parsed = max_successful_values( msg );

  if( out_max_values ) *out_max_values = parsed;
  if( out_packet_sz  ) *out_packet_sz  = off;

  FD_LOG_NOTICE(( "tag=%u claimed=%lu embedded=%lu pkt=%lu ok=%d parsed=%lu",
                  msg_tag, claimed_values_len, count, off, ok, parsed ));
  return ok;
}

static void
measure_min_sizes( void ) {
  uchar buf[ 256 ];
  ulong off;
  for( ulong i=0UL; i<sizeof(crds_types)/sizeof(crds_types[0]); i++ ) {
    off = 0UL;
    crds_types[ i ].min_sz = crds_types[ i ].append( buf, &off );
    FD_LOG_NOTICE(( "min size %-24s = %3lu bytes, max fit in 1188 = %2lu",
                    crds_types[ i ].name,
                    crds_types[ i ].min_sz,
                    1188UL / crds_types[ i ].min_sz ));
  }
}

static void
test_optimal_packets( void ) {
  ulong best = 0UL;
  char const * best_name = "(none)";

  uint tags[ 2 ] = { FD_GOSSIP_MESSAGE_PUSH, FD_GOSSIP_MESSAGE_PULL_RESPONSE };
  for( ulong i=0UL; i<sizeof(crds_types)/sizeof(crds_types[0]); i++ ) {
    for( ulong t=0UL; t<2UL; t++ ) {
      ulong parsed = 0UL;
      ulong pkt_sz = 0UL;
      try_packet( tags[ t ], 18UL, crds_types[ i ].append, &parsed, &pkt_sz );
      if( parsed > best ) {
        best = parsed;
        best_name = crds_types[ i ].name;
      }
      FD_TEST( parsed < 17UL );
    }
  }

  FD_LOG_NOTICE(( "BEST CASE: %lu successful values with %s (need 17 for OOB at index 17)",
                  best, best_name ));
  FD_TEST( best < 17UL );
}

static void
test_claimed_len_sweep( void ) {
  append_crds_fn_t append = append_epoch_slots_min;
  for( ulong claimed=1UL; claimed<=32UL; claimed++ ) {
    ulong parsed = 0UL;
    try_packet( FD_GOSSIP_MESSAGE_PUSH, claimed, append, &parsed, NULL );
    FD_TEST( parsed < 17UL );
  }
}

static void
test_bounds_check_rejects_large_values_len( void ) {
  uchar packet[ 1232 ];
  ulong off = 0UL;
  uchar from[ 32 ] = {0};

  memset( packet, 0, sizeof(packet) );
  w_u32( packet, &off, FD_GOSSIP_MESSAGE_PUSH );
  w_bytes( packet, &off, from, 32UL );
  w_u64( packet, &off, 18UL ); /* attacker-controlled, above FD_GOSSIP_MESSAGE_MAX_CRDS */

  fd_gossip_message_t msg[ 1 ];
  memset( msg, 0, sizeof(msg) );

  int ok = fd_gossip_message_deserialize( msg, packet, off );
  FD_TEST( !ok );
  FD_LOG_NOTICE(( "bounds check: values_len=18 rejected before loop (ok=%d)", ok ));
}

static void
test_fuzzed_push_packets( fd_rng_t * rng ) {
  for( ulong trial=0UL; trial<100000UL; trial++ ) {
    uchar packet[ 1232 ];
    ulong sz = fd_rng_ulong_roll( rng, 1233UL );
    for( ulong i=0UL; i<sz; i++ ) packet[ i ] = fd_rng_uchar( rng );

    fd_gossip_message_t msg[ 1 ];
    memset( msg, 0, sizeof(msg) );

    int ok = fd_gossip_message_deserialize( msg, packet, sz );
    if( !ok ) continue;

    if( msg->tag!=FD_GOSSIP_MESSAGE_PUSH && msg->tag!=FD_GOSSIP_MESSAGE_PULL_RESPONSE ) continue;

    ulong claimed = (msg->tag==FD_GOSSIP_MESSAGE_PUSH)
      ? msg->push->values_len
      : msg->pull_response->values_len;
    ulong parsed = max_successful_values( msg );

    FD_TEST( parsed < 17UL );
    if( claimed >= 18UL ) {
      FD_LOG_NOTICE(( "fuzz hit claimed>=18: claimed=%lu parsed=%lu pkt=%lu",
                      claimed, parsed, sz ));
      FD_TEST( parsed < 17UL );
    }
  }
}

int
main( int     argc,
      char ** argv ) {
  fd_boot( &argc, &argv );

  FD_LOG_NOTICE(( "=== Gossip OOB reachability proof (real deserializer) ===" ));

  measure_min_sizes();
  test_bounds_check_rejects_large_values_len();
  test_optimal_packets();
  test_claimed_len_sweep();

  uchar rng_mem[ 32 ] __attribute__((aligned(32))) = {0};
  fd_rng_t * rng = fd_rng_join( fd_rng_new( rng_mem, 0U, 0UL ) );
  FD_TEST( rng );
  test_fuzzed_push_packets( rng );

  FD_LOG_NOTICE(( "PASS: no <=1232-byte packet reached index 17 under current CRDS encodings" ));
  FD_LOG_NOTICE(( "PASS: values_len > FD_GOSSIP_MESSAGE_MAX_CRDS is rejected at deserialize time" ));

  FD_LOG_NOTICE(( "pass" ));
  fd_halt();
  return 0;
}