const ENABLED = globalThis.process?.env?.DIAG_RUNTIME_MONITORS === "1";

const registry = new Map();

export class PropertyViolation extends Error {
  constructor(id, statement) {
    super(`property ${id} violated: ${statement}`);
    this.name = "PropertyViolation";
    this.id = id;
    this.statement = statement;
  }
}

export function monitorProperty(id, statement, predicate) {
  if (!ENABLED) return;
  if (typeof predicate !== "function") throw new TypeError(`monitor ${id} needs a predicate`);
  registry.set(id, { id, statement, predicate });
}

export function checkProperty(id, value) {
  if (!ENABLED) return value;
  const monitor = registry.get(id);
  if (!monitor) throw new Error(`runtime monitor ${id} is not registered`);
  if (!monitor.predicate(value)) throw new PropertyViolation(id, monitor.statement);
  return value;
}

export function listMonitors() {
  return [...registry.values()].map(({ id, statement }) => ({ id, statement }));
}
