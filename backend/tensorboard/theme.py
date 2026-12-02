"""Bridge the trainer theme to TensorBoard's native store (pinned 2.21.0)."""
import logging


_ORIGINAL = 'class t{constructor(n){n.select(tl).subscribe(i=>{document.body.classList.toggle("dark-mode",i)})}}'
# Updating the native flag also updates chart rendering, dialogs and legacy
# plugins. A body class alone would leave store-driven chart colors unchanged.
_REPLACEMENT = '''class t{
constructor(n){
this.animaSyncTheme=()=>{
const theme=document.documentElement.dataset.animaTheme;
if(theme)n.dispatch(jE({enableDarkMode:theme!=="light"}));
};
window.addEventListener("anima-theme-change",this.animaSyncTheme);
this.animaThemeSubscription=n.select(tl).subscribe(i=>{
document.body.classList.toggle("dark-mode",i);
const theme=document.documentElement.dataset.animaTheme;
if(theme&&i!==(theme!=="light"))queueMicrotask(()=>this.animaSyncTheme?.());
});
this.animaSyncTheme();
}
ngOnDestroy(){
window.removeEventListener("anima-theme-change",this.animaSyncTheme);
this.animaThemeSubscription.unsubscribe();
this.animaSyncTheme=null;
}
}'''


def patch_theme_bridge(content: bytes) -> bytes:
    text = content.decode("utf-8")
    if text.count(_ORIGINAL) != 1:
        logging.getLogger(__name__).warning(
            "TensorBoard theme bridge skipped: expected one dark-mode supporter"
        )
        return content
    return text.replace(_ORIGINAL, _REPLACEMENT, 1).encode("utf-8")
