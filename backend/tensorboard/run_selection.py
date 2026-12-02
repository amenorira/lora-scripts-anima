"""Connect TensorBoard 2.21's runs store to the hydrated preference bridge."""
import logging


_ORIGINAL = "txe=dh(exe,$ye)"
_FETCH = (
    "exe=Bi(Jye,xe(lg,(t,e)=>{let n=new Map(t.selectionState),"
    "i=e.runsForAllExperiments.length<=500;for(let o of e.runsForAllExperiments)"
    "n.has(o.id)||n.set(o.id,i);return{...t,selectionState:n}})"
)
_REPLACEMENT = """txe=dh((t,e)=>{
let n=exe(t,e),bridge=window.ANIMA_TB_RUN_SELECTION;
if(!bridge)return n;
if(e.type===lg.type)return {...n,selectionState:bridge.restore(
t?.selectionState??new Map,n.selectionState,e.newRuns)};
if((e.type===EE.type||e.type===TE.type||e.type===DE.type)&&
n.selectionState!==t?.selectionState)bridge.save(n.selectionState);
return n;
},$ye)"""


def patch_run_selection(content: bytes) -> bytes:
    text = content.decode("utf-8")
    if text.count(_ORIGINAL) != 1 or text.count(_FETCH) != 1:
        logging.getLogger(__name__).warning(
            "TensorBoard run selection bridge skipped: expected runs reducer not found"
        )
        return content
    return text.replace(_ORIGINAL, _REPLACEMENT, 1).encode("utf-8")
