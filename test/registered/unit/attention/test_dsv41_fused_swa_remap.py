import pytest
import torch,json
from sglang.kernels.ops.attention.dsv4.fused_swa_remap import fused_swa_remap_dequant
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
dsv4_dequantize_k_cache_paged_out = pytest.importorskip("lightop.kvcache").dsv4_dequantize_k_cache_paged_out

@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None, reason="requires idle HCU")
def test_fused_swa_remap_v4_bitwise():
    torch.manual_seed(112802)
    ps=64; bpp=((ps*584+575)//576)*576
    fp8=torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn
    for selected in ([],[0],[0,2,7,19],list(range(256))):
     pages=torch.tensor(selected,device='cuda',dtype=torch.int64)
     count=len(selected)
     buf=torch.zeros((max(count,1),bpp),device='cuda',dtype=torch.uint8)
     data=buf[:,:ps*576].view(-1,ps,576)
     data[:,:,:448].copy_(torch.randn(data.shape[:2]+(448,),device='cuda').to(fp8).view(torch.uint8))
     data[:,:,448:].copy_(torch.randn(data.shape[:2]+(64,),device='cuda').to(torch.bfloat16).view(torch.uint8))
     buf[:,ps*576:ps*584].view(-1,ps,8)[:,:,:7]=torch.randint(120,132,(max(count,1),ps,7),device='cuda',dtype=torch.uint8)
     for n in (0,1,16,17,512,513,4096,16384):
      ids=torch.randint(-128,300*ps,(n,),device='cuda',dtype=torch.int32)
      if n>=16:
       ids[:8]=torch.tensor([-1,-9,0,63,64,19*ps,300*ps,2**30],device='cuda',dtype=torch.int32)
      if count and n>=512:
       ids[8:]=pages[torch.randint(count,(n-8,),device='cuda')].int()*ps+torch.randint(ps,(n-8,),device='cuda')
      pg=ids.long()//ps; off=ids.long()%ps
      slots=torch.searchsorted(pages,pg)
      safe_slot=slots.clamp(0,max(count-1,0))
      matched=(pages[safe_slot]==pg) if count else torch.zeros_like(pg,dtype=torch.bool)
      valid=(ids>=0)&(ids<300*ps)&(slots<count)&matched
      # All reference gathers use safe addresses even for invalid input IDs.
      flat=buf.flatten()
      start=safe_slot*bpp+off*576
      raw=flat[start[:,None]+torch.arange(448,device='cuda')].contiguous().view(fp8)
      scalestart=safe_slot*bpp+ps*576+off*8
      scales=flat[scalestart[:,None]+torch.arange(7,device='cuda')].int().repeat_interleave(64,dim=1)
      vals=(raw.float()*torch.exp2((scales-127).float())).bfloat16()
      rope=flat[start[:,None]+448+torch.arange(128,device='cuda')].contiguous().view(torch.bfloat16)
      ref=torch.zeros((n,1,512),device='cuda',dtype=torch.bfloat16)
      ref[:,0,:448]=torch.where(valid[:,None],vals,0)
      ref[:,0,448:]=torch.where(valid[:,None],rope,0)
      out=torch.full_like(ref,123)
      fused_swa_remap_dequant(buf,ids,pages,ps,300,out)
      torch.cuda.synchronize()
      mismatch=(ref.view(torch.int16)!=out.view(torch.int16)).sum().item()
      assert mismatch==0,(count,n,mismatch)
      mapped=torch.where(valid,slots*ps+off,-1).int()
      lo=torch.empty_like(ref)
      if n:
       dsv4_dequantize_k_cache_paged_out(buf,mapped,lo,ps)
       torch.cuda.synchronize()
       assert torch.equal(lo.view(torch.int16),out.view(torch.int16)),('lightop',count,n)
      row=dict(pages=count,n=n,mismatch=mismatch)
      print(json.dumps(row),flush=True)
    print('SWA_SAFE_FUSION_VALIDATED',flush=True)
