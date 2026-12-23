const test = require('node:test');
const assert = require('node:assert/strict');
const TargetSlots = require('../ingenuity/static/js/targets.js');

const person = x => ({class: 'person', center: [x, 180], box: [x-60, 50, x+60, 310]});

test('repeated status packets and one-frame flashes do not create buttons', () => {
    const slots = new TargetSlots();
    slots.update(1, [person(100)], 0);
    slots.update(1, [person(100)], 100);
    assert.deepEqual(slots.rows(), []);
    slots.update(2, [], 200);
    slots.update(3, [person(100)], 300);
    assert.deepEqual(slots.rows(), []);
    slots.update(4, [person(103)], 400);
    assert.deepEqual(slots.rows()[0].selection, {index: 0, version: 4});
});

test('same-class neighbours keep their slots when YOLO changes order', () => {
    const slots = new TargetSlots();
    for (const v of [1,2]) slots.update(v, [100,160,220].map(person), v*100);
    const before = slots.rows();
    assert.equal(before.length, 3);
    const pressed = before[0].selection;
    slots.update(3, [220,160,100].map(person), 300);
    assert.deepEqual(slots.rows().map(t => t.selection.index), [2,1,0]);
    assert.deepEqual(pressed, {index: 0, version: 2});
    assert.equal(slots.rows()[0], before[0]);
});

test('ambiguous crossings disable rows until two positions can be separated', () => {
    const slots = new TargetSlots();
    for (const v of [1,2]) slots.update(v, [100,180].map(person), v*100);
    slots.update(3, [140].map(person), 300);
    assert.deepEqual(slots.rows().map(t => t.selection), [null,null]);
    slots.update(4, [138,142].map(person), 400);
    assert.deepEqual(slots.rows().map(t => t.selection), [null,null]);
    slots.update(5, [175,105].map(person), 500);
    assert.deepEqual(slots.rows().map(t => t.selection.index), [1,0]);
});

test('a dropout reserves the row for 1.2 s, then a different object can reuse it', () => {
    const slots = new TargetSlots();
    const pair = [100,400].map(person);
    for (const v of [1,2]) slots.update(v, pair, v*100);
    const [left, right] = slots.rows();
    slots.update(3, [person(400)], 300);
    assert.equal(left.selection, null);
    slots.update(4, pair, 800);
    assert.equal(slots.rows()[0], left);
    assert.equal(left.selection.version, 4);
    slots.update(5, [person(400)], 1500);
    slots.update(6, [person(400)], 2000);
    assert.deepEqual(slots.rows(), [right]);
    assert.equal(right.slot, 1);
    const cup = {...person(100), class: 'cup'};
    for (const v of [7,8]) slots.update(v, [cup, person(400)], 1400+v*100);
    assert.equal(slots.rows()[0].object.class, 'cup');
    assert.equal(slots.rows()[0].slot, 0);
    assert.equal(slots.rows()[1], right);
    slots.update(8, [cup, person(400)], 3500);
    assert.deepEqual(slots.rows(), []);
});
