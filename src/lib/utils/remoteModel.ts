import { ask } from "@tauri-apps/plugin-dialog";
import type { ModelInfo } from "@/bindings";
import type { TFunction } from "i18next";

export const isRemoteModel = (model: ModelInfo | undefined): boolean =>
  model?.source === "Remote";

/**
 * Remote transcription is opt-in because recorded audio leaves the device.
 * The backend independently requires the matching allowRemote flag so callers
 * that cannot show this confirmation cannot select a remote model by accident.
 */
export const confirmRemoteModelSelection = async (
  model: ModelInfo | undefined,
  t: TFunction,
): Promise<boolean> => {
  if (!isRemoteModel(model)) return true;

  return ask(t("modelSelector.cloudConsent.message"), {
    title: t("modelSelector.cloudConsent.title"),
    kind: "warning",
    okLabel: t("modelSelector.cloudConsent.confirm"),
    cancelLabel: t("modelSelector.cancel"),
  });
};
