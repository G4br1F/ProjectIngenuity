/* Dashboard row stability only. The server still validates the original
 * detection index and version against the live frame on every selection. */
class TargetSlots {
    static grace = 1200;

    constructor() {
        this.reset();
    }

    reset() {
        this.tracks = [];
        this.version = null;
    }

    distance(a, b) {
        if (a.class !== b.class || !a.center || !b.center) return Infinity;
        const span = d => d.box ? Math.hypot(d.box[2]-d.box[0], d.box[3]-d.box[1]) : 0;
        const limit = Math.min(180, Math.max(75, .6 * Math.max(span(a), span(b))));
        const distance = Math.hypot(a.center[0]-b.center[0], a.center[1]-b.center[1]);
        return distance <= limit ? distance : Infinity;
    }

    update(version, objects, now) {
        this.tracks = this.tracks.filter(track => now - track.seen < TargetSlots.grace);
        if (version === this.version) return;
        this.version = version;
        const pairs = [];
        const nearestTrack = new Map();
        const nearestObject = new Map();
        for (const track of this.tracks) {
            track.selection = null;
            objects.forEach((object, index) => {
                const distance = this.distance(track.object, object);
                if (!Number.isFinite(distance)) return;
                pairs.push({track, index, distance});
                nearestTrack.set(index, Math.min(distance, nearestTrack.get(index) ?? Infinity));
                nearestObject.set(track, Math.min(distance, nearestObject.get(track) ?? Infinity));
            });
        }
        // Only compare plausible nearest neighbours. Ties between two remote
        // alternatives must not hide a third, clearly matching person.
        const candidates = pairs.filter(({track, index, distance}) =>
            distance < nearestTrack.get(index) + 20 && distance < nearestObject.get(track) + 20);
        const trackCount = new Map();
        const objectCount = new Map();
        for (const {track, index} of candidates) {
            trackCount.set(index, (trackCount.get(index) ?? 0) + 1);
            objectCount.set(track, (objectCount.get(track) ?? 0) + 1);
        }
        const occupied = new Set(this.tracks.map(t => t.slot));
        let next = 0;
        for (const {track, index} of candidates) {
            if (trackCount.get(index) !== 1 || objectCount.get(track) !== 1) continue;
            track.object = objects[index];
            track.selection = {index, version};
            track.seen = now;
            if (track.slot === null) {
                while (occupied.has(next)) next++;
                track.slot = next;
                occupied.add(next);
            }
        }
        // A single, unconfirmed detection is never given a button.
        this.tracks = this.tracks.filter(t => t.slot !== null || t.selection);
        objects.forEach((object, index) => {
            if (!trackCount.has(index)) {
                this.tracks.push({object, slot: null, selection: null, seen: now});
            }
        });
    }

    rows() {
        return this.tracks.filter(t => t.slot !== null).sort((a, b) => a.slot - b.slot);
    }
}

if (typeof module !== 'undefined') module.exports = TargetSlots;
