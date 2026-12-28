#!/usr/bin/env python3
"""Exercise keyboard and small-screen flows in a packaged Linux window."""
import argparse
from pathlib import Path
import shutil
import tempfile

from gui import controller, launch


# WebDriver keyboard actions exercise WebKit's native focus and dialog behavior.
TAB, ENTER, ESCAPE, SPACE = "\ue004", "\ue007", "\ue00c", "\ue00d"


def press(app, key):
    app.call("POST", "/actions", {"actions": [{
        "type": "key", "id": "keyboard",
        "actions": [{"type": action, "value": key} for action in ("keyDown", "keyUp")],
    }]})


def focused(app, selector):
    try:
        app.wait(lambda: app.js("return document.activeElement.matches(arguments[0])", selector))
    except AssertionError:
        actual = app.js("return [document.activeElement.tagName, document.activeElement.getAttribute('aria-label')]")
        raise AssertionError((selector, actual)) from None


def check_fit(app):
    # Check the page and sheets separately. A long list can scroll inside its own panel.
    overflow = app.js("""
        return [...document.querySelectorAll('html, main, main > header, aside, dialog[open], .panel, .contents')]
            .filter(n => n.clientWidth && n.scrollWidth > n.clientWidth + 1)
            .map(n => [n.tagName, n.className, n.clientWidth, n.scrollWidth, n.innerText.slice(0, 50)])
    """)
    assert not overflow, overflow


def resize(app, width):
    app.call("POST", "/window/rect", {"width": width, "height": 800})
    app.wait(lambda: app.js("return innerWidth") == width)
    check_fit(app)


def check_keyboard(app):
    app.js("document.querySelector('main header .primary').focus()")
    press(app, "/")
    focused(app, "dialog[open] input[type=search]")
    press(app, ESCAPE)
    focused(app, "main header .primary")
    press(app, "/")
    focused(app, "dialog[open] input[type=search]")
    check_fit(app)
    press(app, TAB)
    focused(app, "dialog button.row")
    # Bare Xvfb can leave the resized window inactive. WebKit only paints
    # :focus-visible when the top-level window itself has input focus.
    assert app.js("""
        const el = document.activeElement;
        return !document.hasFocus() || (el.matches(':focus-visible') && getComputedStyle(el).outlineStyle !== 'none')
    """)
    press(app, ESCAPE)
    focused(app, "main header .primary")
    press(app, ENTER)
    focused(app, "dialog[open] h2")
    press(app, TAB)
    focused(app, 'dialog button[aria-label="Close dialog"]')
    press(app, ENTER)
    focused(app, "main header .primary")


def check_menu(app):
    app.js("""document.querySelector('[aria-label="Open menu"]').focus()""")
    press(app, ENTER)
    focused(app, '[aria-label="Close menu"]')
    assert app.js("return document.querySelector('main').inert")
    check_fit(app)
    press(app, ESCAPE)
    focused(app, '[aria-label="Open menu"][aria-expanded=false]')
    assert app.js("return !document.querySelector('main').inert")
    press(app, ENTER)
    focused(app, '[aria-label="Close menu"]')
    press(app, "/")
    focused(app, "dialog[open] input[type=search]")
    press(app, ESCAPE)
    focused(app, '[aria-label="Open menu"]')


def check_sections(app):
    for page, text in (("Resources", "On this computer"), ("Paid compute", "Price calculator"),
                       ("Workers", "Add worker"), ("Overview", "Take the tour")):
        app.click("Open menu", "body")
        focused(app, '[aria-label="Close menu"]')
        app.js("""
            [...document.querySelectorAll('nav button')].find(b => b.innerText.trim() === arguments[0]).focus()
        """, page)
        press(app, ENTER)
        focused(app, "main")
        app.expect(text)
        check_fit(app)
        if page == "Overview":
            app.click("Fill my farm", "main")
            app.expect("Add folder")
            check_fit(app)
            app.js("""document.querySelector('dialog button[aria-label="Replot"]').focus()""")
            press(app, ENTER)
            focused(app, 'dialog button[aria-label="Replot"][aria-pressed=true]')
            app.expect("Existing PoS1 files can be deleted")
            check_fit(app)
            press(app, ESCAPE)
        if page == "Paid compute":
            assert app.js("""
                const header = document.querySelector('main header');
                return header.querySelector('h1 + .tag')?.innerText.trim() === 'Test funds only' &&
                    header.querySelector('.actions').innerText.trim() === 'Try both sides';
            """)
            app.click("Buy", "main")
            for choice in ("Help my fill", "Buy plot files"):
                app.click(choice, "main")
                app.expect("Find paid pools")
                check_fit(app)
                press(app, ESCAPE)
        if page == "Workers":
            app.click("Add worker", "main")
            app.click("Manage membership", "main")
            app.expect("Who can lend")
            check_fit(app)


def check_appearance(app):
    app.click("Settings", "aside")
    initial = app.js("""
        const main = document.querySelector('main');
        return [getComputedStyle(document.body).backgroundColor, parseFloat(getComputedStyle(main).gap)]
    """)
    app.click("High contrast", "main")
    for label in ("Compact spacing", "Reduce motion"):
        assert app.js("""
            const row = [...document.querySelectorAll('main label')].find(l=>l.innerText.includes(arguments[0]));
            if (!row) return false;
            row.querySelector('input').focus();
            return true
        """, label)
        press(app, SPACE)
    assert app.js("""
        const {theme, density, motion} = document.documentElement.dataset;
        const button = document.querySelector('main [aria-pressed=true]');
        return theme === 'contrast' && density === 'compact' && motion === 'off' &&
            getComputedStyle(document.body).backgroundColor !== arguments[0] &&
            parseFloat(getComputedStyle(document.querySelector('main')).gap) < arguments[1] &&
            button.innerText.includes('High contrast') && getComputedStyle(button).transitionDuration === '0s'
    """, *initial)
    check_fit(app)
    app.click("Overview", "nav")


def check_tour(app, root):
    def saved():
        state = root / "data" / "xchplot2"
        return ({path: path.stat().st_mtime_ns for path in state.rglob("*") if path.is_file()},
                app.js("return JSON.stringify(localStorage)"))

    before = saved()
    app.click("Explore the example farm" if app.js("return innerWidth") == 360 else "Take the tour", "main")
    app.expect("Pause job")
    check_fit(app)
    app.click("How to read this map", "main")
    app.expect("The lines show how work is grouped")
    app.click("How to read this map", "main")
    assert app.js("""
        const rack = document.querySelector('[aria-label="Farm map"]');
        const labels = rack.querySelectorAll('.hub span, .bay-label span');
        return rack.querySelectorAll('.bay').length === 12 && [...labels].every(e =>
            !e.clientHeight || (e.clientHeight <= 24 && e.scrollWidth <= e.clientWidth + 1));
    """)
    for part in (".node", ".hub", ".bay"):
        app.js("document.querySelector('main .map ' + arguments[0]).click()", part)
        app.expect("Guided examples")
        check_fit(app)
        press(app, ESCAPE)
        app.wait(lambda: app.js("return !document.querySelector('dialog')"))
    app.click("Pause job", "main")
    app.expect("Guided examples")
    check_fit(app)
    press(app, ESCAPE)
    app.wait(lambda: app.js("return !document.querySelector('dialog')"))
    app.click("New job", "main")
    app.click("Review 12 drives")
    app.click("Back")
    app.click("Review 12 drives")
    app.click("Start example fill")
    app.click("See the overview")
    if app.js("return innerWidth") == 360:
        for name in ("Workers", "Help"):
            app.click("Open menu", "body")
            app.click(name, "aside")
            app.expect("Guided examples")
            press(app, ESCAPE)
            focused(app, '[aria-label="Open menu"]')
        app.click("Open menu", "body")
        app.click("Exit tour", "aside")
        focused(app, "main")
    elif app.js("return !!document.querySelector('main header button.tour')?.getClientRects().length"):
        app.click("Paid compute", "nav")
        app.expect("Testnet11 demo")
        assert app.js("return document.querySelectorAll('main header .tag').length === 1")
        check_fit(app)
        app.click("Exit tour · Testnet11 demo", "body")
    else:
        app.click("Exit tour · Fictional farm", "body")
    app.expect("Try a practice plot")
    assert saved() == before, "Tour changed controller data or preferences"
    assert not list(root.rglob("*.gplot"))


def check_practice(app, root):
    app.click("Try a practice plot", "main")
    app.expect("Practice passed.", timeout=60)
    app.expect("full proofs verified.")
    app.expect("Test file removed.")
    check_fit(app)
    assert not list(root.rglob("*.gplot"))


def check_missing(binaries):
    with tempfile.TemporaryDirectory(prefix="xchplot2 incomplete GUI ") as work:
        root = Path(work)
        for name in ("xchplot2-gui", "xchplot2-controller"):
            shutil.copy2(binaries / name, root)
        with controller(root, root, {"TMPDIR": work}), launch(root / "xchplot2-gui") as app:
            app.expect("Plotter unavailable")
            app.expect("Extract the whole xchplot2 archive")
            assert app.js("""
                return [...document.querySelectorAll('main button')].some(b =>
                    b.disabled && b.innerText.includes('Try a practice plot'))
            """)
            resize(app, 360)
            check_tour(app, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    binaries = args.package.resolve() / "bin"
    with tempfile.TemporaryDirectory(prefix="xchplot2 GUI ") as work:
        root = Path(work)
        with controller(binaries, root, {"TMPDIR": work}), launch(binaries / "xchplot2-gui") as app:
            resize(app, 1280)
            check_keyboard(app)
            check_tour(app, root)
            check_appearance(app)
            for width in (412, 360):
                resize(app, width)
                check_menu(app)
                check_keyboard(app)
                check_tour(app, root)
            check_sections(app)
            check_practice(app, root)
    check_missing(binaries)
    print("Keyboard, appearance, layouts, fictional examples, CPU practice and missing plotter passed")


if __name__ == "__main__":
    main()
