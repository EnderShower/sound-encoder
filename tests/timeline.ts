// A synthetic clip timeline for the data pack / machine tests, shaped like a short
// encoded clip (about 100 sounds and 70 stops of 60 events over 40 ticks).
import type { TimelineEvent } from "../src/datapack";

const NAMES = [
    "block.note_block.harp", "block.note_block.bass", "block.note_block.bell", "block.note_block.flute",
    "block.note_block.chime", "block.note_block.guitar", "block.note_block.xylophone", "block.note_block.pling",
    "block.lava.ambient", "block.lava.pop", "block.fire.ambient", "block.water.ambient", "block.stone.break",
    "block.wood.place", "block.anvil.land", "block.bell.use", "block.chest.open", "block.chest.close",
    "block.amethyst_block.chime", "block.beacon.ambient", "block.portal.ambient", "block.lever.click",
    "entity.cat.ambient", "entity.cow.ambient", "entity.pig.ambient", "entity.sheep.ambient",
    "entity.chicken.ambient", "entity.wolf.ambient", "entity.horse.ambient", "entity.villager.ambient",
    "entity.villager.yes", "entity.villager.no", "entity.allay.ambient_without_item", "entity.bee.loop",
    "entity.blaze.ambient", "entity.creeper.primed", "entity.enderman.ambient", "entity.ghast.ambient",
    "entity.warden.ambient", "entity.warden.death", "entity.zombie.ambient", "entity.skeleton.ambient",
    "entity.player.hurt", "entity.player.levelup", "entity.experience_orb.pickup", "entity.item.pickup",
    "entity.generic.explode", "entity.firework_rocket.blast", "entity.lightning_bolt.thunder", "entity.parrot.ambient",
    "item.trident.throw", "item.bucket.fill", "item.armor.equip_iron", "item.book.page_turn",
    "ambient.cave", "ambient.underwater.loop", "music_disc.cat", "weather.rain",
    "ui.button.click", "ui.toast.in", "particle.soul_escape", "block.respawn_anchor.charge",
];

export function syntheticTimeline(): TimelineEvent[] {
    let seed = 11;
    const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
    const ev = (i: number) => `minecraft:${NAMES[i % NAMES.length]}`;
    const tl: TimelineEvent[] = [];
    const played: string[] = [];
    for (let i = 0; i < 100; i++) {
        // every event is used at least once, then random ones
        const e = ev(i < NAMES.length ? i : Math.floor(rnd() * NAMES.length));
        played.push(e);
        tl.push({ tick: Math.floor(rnd() * 40), action: "play", event: e, pitch: +(0.5 + rnd() * 1.5).toFixed(5), volume: +(0.05 + rnd() * 0.95).toFixed(4) });
    }
    for (let i = 0; i < 73; i++) tl.push({ tick: 1 + Math.floor(rnd() * 39), action: "stop", event: played[Math.floor(rnd() * played.length)] });
    tl.sort((a, b) => a.tick - b.tick || (a.action === b.action ? 0 : a.action === "stop" ? -1 : 1));
    tl.push({ tick: 40, action: "end", stop_events: [ev(0)] });
    return tl;
}
