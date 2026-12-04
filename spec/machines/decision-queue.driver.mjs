import { createSerialQueue } from "../../src/util.mjs";

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

export async function trace() {
  const events = [];
  const queue = createSerialQueue();
  let active = 0;

  const release = () => {
    active -= 1;
    events.push({ event: "settle", to: active === 0 ? "idle" : "busy" });
  };

  const submit = () => {
    active += 1;
    events.push({ event: "submit", to: "busy" });
    return queue(async () => {
      await tick();
      release();
    });
  };

  const first = submit();
  const second = submit();
  await Promise.all([first, second]);
  return events;
}
