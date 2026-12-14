// Shared offline print-window helper for all printable calibration target SVGs.
//
// Passing 'noopener' or 'noreferrer' in window.open() features forces all modern
// browsers (per HTML Living Standard) to return null, which breaks printing.
// Open the blank window without those features, write the print HTML, and sever
// window.opener explicitly afterward for reverse-tabnabbing safety.

export function openPrintHtmlWindow(
  html: string,
  onPopupBlocked?: () => void,
): boolean {
  const win = window.open('', '_blank');
  if (!win) {
    onPopupBlocked?.();
    return false;
  }
  win.document.open();
  win.document.write(html);
  win.document.close();
  win.opener = null;
  return true;
}
