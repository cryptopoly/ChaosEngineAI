import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { TensorfoldNotOffered } from "../TensorfoldNotOffered";

describe("TensorfoldNotOffered (B1296)", () => {
  it("says why and names the downloaded models TensorFold runs", () => {
    const html = renderToStaticMarkup(
      <TensorfoldNotOffered modelName="Llama 3 8B" served={[{ key: "a", label: "Qwen3.8 27B" }]} onSelect={() => undefined} />,
    );
    expect(html).toContain("TensorFold is not offered for Llama 3 8B");
    expect(html).toContain("Of your downloaded models it runs:");
    expect(html).toContain(">Qwen3.8 27B</button>");
  });

  it("says when none of the downloaded models is one", () => {
    const html = renderToStaticMarkup(<TensorfoldNotOffered modelName="Llama 3 8B" served={[]} onSelect={() => undefined} />);
    expect(html).toContain("None of your downloaded models is one of them.");
  });
});
