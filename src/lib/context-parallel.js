// Standalone DCP partitions TP ranks. With PCP enabled, DCP can reuse either
// the PCP group or the full TP × PCP group without adding devices.
export function supportsDcpSize(tp, pcp, dcp) {
  if (!Number.isSafeInteger(dcp) || dcp < 1) return false;
  if (pcp === 1) return tp % dcp === 0;
  return dcp === 1 || dcp === pcp || dcp === tp * pcp;
}
