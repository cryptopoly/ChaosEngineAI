/**
 * The name a client sends as `model`, as `GET /v1/models` lists it: the model's id, or its name when the id is a path
 * on this computer (AA-15, AA-25).
 */
export function clientModelName(model: { ref: string; name: string }): string {
  return /^(~|[\\/]|[a-z]:[\\/])/i.test(model.ref) ? model.name : model.ref;
}
