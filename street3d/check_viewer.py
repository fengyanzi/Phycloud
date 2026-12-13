"""Optional headless smoke test for the local, offline CloudStreets HTML."""
import argparse
import base64
from pathlib import Path

from playwright.sync_api import sync_playwright


def run(page, path, out):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None)
    page.set_default_timeout(45000)
    page.goto(path.resolve(strict=True).as_uri())
    page.wait_for_selector("#loading", state="hidden")
    if out:
        out.mkdir(parents=True, exist_ok=False)

    def grab(name=None):
        page.wait_for_function("()=>ready && !busy && !desired")
        img = page.evaluate("""()=>{draw(false);
            return canvas.toDataURL("image/jpeg",0.96).split(",")[1];}""")
        if out and name:
            (out / (name + ".jpg")).write_bytes(base64.b64decode(img))
        return img

    def change(name, val):
        page.evaluate("""([id,v])=>{
            const el=document.getElementById(id);
            el.value=v;
            el.dispatchEvent(new Event("input"));
        }""", [name, val])
        if name != "pos":
            page.wait_for_function("""()=>!busy&&!desired&&
                Math.abs(activeGain-Number($('gain').value)/100)<1e-6&&
                Math.abs(activeSun[2]-Math.sin(Number($('elev').value)*rad))<1e-6&&
                Math.abs(activeSun[0]-Math.sin(Number($('az').value)*rad)*
                    Math.cos(Number($('elev').value)*rad))<1e-6""")

    def preset(name):
        page.locator(f'[data-cam="{name}"]').click()

    original = grab("oblique")
    images = {original}
    for name in ("top", "along", "side", "base", "near"):
        preset(name)
        images.add(grab(name))
    assert len(images) == 6, "Camera presets produced duplicate frames"
    start = page.evaluate("()=>[camera.yaw,camera.d]")
    page.mouse.move(720, 520)
    page.mouse.down()
    page.mouse.move(805, 480, steps=3)
    page.mouse.up()
    page.mouse.wheel(0, -230)
    page.wait_for_function("([y,d])=>camera.yaw!==y && camera.d<d", arg=start)
    page.click("#slice")
    first = grab("cut")
    change("pos", 133)
    assert first != grab(), "Moving the cut plane did not change the frame"
    page.click("#slice")
    preset("oblique")
    for switch in ("heat", "shadow", "detail"):
        page.click("#" + switch)
        assert grab(switch) != original, switch + " did not change the frame"
        page.click("#" + switch)
    change("az", 183)
    light = grab()
    change("elev", 10)
    assert light != original and light != grab(), "Sun direction had no effect"
    change("gain", 0)
    assert grab() != original, "Zero gain had no effect"
    page.click("#reset")
    assert grab() == original, "Reset did not reproduce the first frame"
    page.keyboard.press("h")
    assert not page.locator("#panel").is_visible()
    page.keyboard.press("h")
    with page.expect_download() as event:
        page.click("#save")
    assert Path(event.value.path()).read_bytes().startswith(bytes.fromhex("89504e470d0a1a0a"))
    assert page.evaluate("()=>gl.getError()") == 0
    page.set_viewport_size({"width": 390, "height": 844})
    page.reload()
    page.wait_for_selector("#loading", state="hidden")
    assert page.evaluate("()=>document.documentElement.scrollWidth===innerWidth")
    assert not errors, errors
    print("PASS: six views, navigation, cut, shading, light, gain, reset, PNG, layout, offline")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so smoke assertions are active")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path, nargs="?", default=Path("output/street3d/CloudStreets_3D.html"))
    parser.add_argument("--browser", type=Path, help="Override local Chrome executable")
    parser.add_argument("--out", type=Path, help="Optional fresh directory for rendered views")
    args = parser.parse_args()
    options = {"executable_path": str(args.browser)} if args.browser else {"channel": "chrome"}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, **options)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 920}, accept_downloads=True)
            run(page, args.html, args.out)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
