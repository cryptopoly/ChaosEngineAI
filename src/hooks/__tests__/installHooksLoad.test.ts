import { expect, it, vi } from "vitest";

// FE-4: the Studios load these hooks with everything else, so a test of some other panel, whose stand-in for the api
// holds only the calls of that panel, must still be able to load them. They read the api when it is used.
vi.mock("../../api", () => ({}));

it("the install hooks load without touching the api", async () => {
  const hooks = await Promise.all([
    import("../useMfluxInstall"), import("../useLtx2Install"), import("../useTensorfoldInstall"),
    import("../useMtplxInstall"), import("../useLlamaCudaInstall"), import("../useVllmInstall"),
  ]);
  expect(hooks).toHaveLength(6);
});
