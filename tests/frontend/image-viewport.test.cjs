const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend} = require('./helpers.cjs');
const {withAnimationFrames} = require('./helpers-animation.cjs');
loadGlobalFrontend(['shared/image-viewport']);

function fixture() {
  const captures = new Set();
  const image = {clientWidth: 500, clientHeight: 500, naturalWidth: 500, naturalHeight: 500};
  const stage = {clientWidth: 500, clientHeight: 500, querySelector: () => image,
    getBoundingClientRect: () => ({left: 0, top: 0, width: 500, height: 500}),
    setPointerCapture: id => captures.add(id), hasPointerCapture: id => captures.has(id), releasePointerCapture: id => captures.delete(id)};
  const view = window.AnimaImageViewport.create(); view.$refs = {viewport: stage};
  const event = {currentTarget: stage, pointerId: 7, button: 0, clientX: 350, clientY: 250, deltaY: -100,
    preventDefault() {}, stopPropagation() {}};
  return {view, stage, event, captures};
}

test('sidebar wheel zoom anchors the pointer and dragging releases capture when its view is destroyed', () => {
  const {view, event, captures} = fixture();
  view.zoom(event);
  assert.equal(view.scale, 1.18);
  assert(Math.abs((100 - view.x) / view.scale - 100) < 0.0001);
  view.startPan(event); assert(captures.has(7));
  const previousX = view.x;
  view.movePan({...event, pointerId: 8, clientX: 400});
  assert.equal(view.x, previousX, 'unrelated pointers cannot move the image');
  view.movePan({...event, clientX: 400});
  assert.equal(view.x, previousX + 50);
  view.destroy(); assert.equal(captures.size, 0); assert.equal(view.panning, false);
});

test('zoom, image changes, resize and destruction cancel pending reset writes', () => withAnimationFrames(({tick, frames}) => {
  for (const interrupt of ['zoom', 'image', 'resize', 'destroy']) {
    const {view, event} = fixture(); view.apply({scale: 3, x: 120, y: -80});
    view.reset(); tick(0); tick(45);
    const stale = [...frames.values()][0];
    if (interrupt === 'zoom') view.zoom(event);
    if (interrupt === 'image') view.reset(false);
    if (interrupt === 'resize') view.constrain();
    if (interrupt === 'destroy') view.destroy();
    const selected = view.view();
    stale(200); tick(90);
    assert.deepEqual(view.view(), selected, interrupt);
    assert.equal(frames.size, 0, interrupt);
  }
}));

test('pointer writes use the latest position once per frame and flush the final point on release', () => withAnimationFrames(({tick, frames}) => {
  const {view, event, captures} = fixture(); view.apply({scale: 2, x: 0, y: 0});
  view.startPan(event);
  for (let x = 351; x <= 450; x++) view.movePan({...event, clientX: x});
  assert.equal(view.x, 0); assert.equal(frames.size, 1);
  tick(0); assert.equal(view.x, 100);
  view.movePan({...event, clientX: 480});
  const stale = [...frames.values()][0];
  view.stopPan(event);
  assert.equal(view.x, 130); assert.equal(frames.size, 0); assert.equal(captures.size, 0);
  stale(100); assert.equal(view.x, 130);
}));

test('smoothWheel scales fine trackpad deltas proportionally and animated reset settles to 1', () => withAnimationFrames(({tick}) => {
  const {stage, event} = fixture();
  const view = window.AnimaImageViewport.create({scale: 1, x: 0, y: 0}, {smoothWheel: true});
  view.$refs = {viewport: stage};
  view.zoom({...event, deltaY: -12, deltaX: 0, deltaMode: 0});
  assert.ok(view.scale > 1.01 && view.scale < 1.03);
  view.reset(false);
  view.zoom({...event, deltaY: -120, deltaX: 0, deltaMode: 0});
  assert.ok(view.scale > 1.17 && view.scale < 1.20);
  view.reset(true); tick(0); tick(100);
  assert.equal(view.animating, false); assert.equal(view.scale, 1);
}));
