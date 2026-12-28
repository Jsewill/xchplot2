#!/usr/bin/env python3
"""Buy a file and hire for a disposable fill in the packaged Linux window using SpendSim."""

import argparse
import asyncio
import importlib.util
import os
from pathlib import Path
import re

from gui import controller, launch


RATE = "0.000000000123"
TOTAL = "0.000000000246"
ALLOWANCE = "0.0005"
DEPOSIT = "0.000500000246"


def term(app, label):
    return app.js("""
        const dt = Array.from(document.querySelectorAll('dialog dt')).find(n=>n.textContent.trim()===arguments[0]);
        return dt.nextElementSibling.innerText.trim();
    """, label)


def check_fields(app, fields):
    for name, expected in fields.items():
        assert app.js("return document.getElementById('field-'+arguments[0])?.value===arguments[1]",
                      name, str(expected)), name


def confirm(app, label):
    app.expect(label)
    assert app.js("return !!document.querySelector('dialog button.warning:disabled')")
    app.js("document.querySelector('dialog .check input').click()")
    app.click(label)


def reject_stale(app, lab, label, message):
    # The next node estimate differs from the one the user reviewed.
    lab.chain.fee_quotes.append([9, 6, 5])
    confirm(app, label)
    app.expect(message)
    assert not lab.chain.fee_quotes and not lab.chain.submitted
    assert not app.js("return document.querySelector('dialog').innerText.includes('Copy address')")
    app.click("Edit request")


def offer(app, sim, node, review_pool=False):
    app.action("market earn")
    app.enter({**node, "profile": "seller", "devices": "cpu",
               "max-members": 2, "group-members": 2, "price": RATE, "payout": sim.address(sim.SELLER)})
    if review_pool:
        # Hardware checks do not resolve a saved name. The pool could be public.
        app.enter({"pool": "orchard"})
        app.click("Check this device")
        app.expect("A pool selected by name or link can be public")
        assert not app.js("return document.querySelector('dialog').textContent.includes('orchard')")
        app.click("Edit")
        app.wait(lambda: app.js("return document.getElementById('field-pool')?.value==='orchard'"))
    app.enter({"pool": "", "listen": "127.0.0.1:0"})
    app.click("Check this device")
    app.expect("Device and temporary space checked")
    app.click("Publish offer")
    app.expect("Private provider invitation")
    assert app.js("""
        const dialog = document.querySelector('dialog');
        if (dialog.querySelector('textarea') || dialog.textContent.includes('xchplot2://earn/')) return false;
        Array.from(dialog.querySelectorAll('summary')).find(s=>s.innerText==='Show private invitation').click();
        return true;
    """)
    app.wait(lambda: app.js("return !!document.querySelector('dialog textarea[readonly]')"))
    link = app.js("return document.querySelector('dialog textarea[readonly]').value")
    assert link.startswith("xchplot2://earn/127.0.0.1:") and "#" in link
    app.click("Keep in background")
    return {**node, "profile": "buyer", "sources": link}


def select_provider(app, buyer, action):
    app.action("market offers")
    app.enter(buyer)
    app.click("Continue")
    app.expect("Provider offers")
    assert app.js("""
        const row = document.querySelector('dialog button.row.offer');
        if (!row?.innerText.includes(arguments[0])) return false;
        row.click();
        return true;
    """, RATE)
    app.click(action)
    check_fields(app, {**buyer, "max-price": RATE})


def reserve(app, lab, sim, node, destination):
    buyer = offer(app, sim, node, review_pool=True)
    select_provider(app, buyer, "Buy plot files")
    app.enter({"out": destination, "group-members": 2, "farmer-pk": sim.FARMER,
               "pool-contract-address": sim.POOL, "refund": sim.address(sim.BUYER), "budget": RATE})
    app.click("Review quote")
    app.expect("This order exceeds your budget")
    assert not app.js("return document.querySelector('dialog').innerText.includes('Reserve work')")
    assert not list(destination.iterdir()) and not lab.chain.submitted
    app.click("Edit request")
    check_fields(app, buyer)
    app.enter({"budget": TOTAL})
    app.click("Review quote")
    app.expect("Wallet amount per invoice")
    assert term(app, "Plotting price") == TOTAL + " TXCH"
    assert term(app, "Wallet amount per invoice") == TOTAL + " TXCH"
    assert not app.js("return document.querySelector('dialog').textContent.includes(arguments[0])", buyer["sources"])
    assert not list(destination.iterdir()) and not lab.chain.submitted
    reject_stale(app, lab, "Reserve work", "Nothing was reserved")
    check_fields(app, {**buyer, "budget": TOTAL, "out": destination})
    app.enter({"max-fee": ALLOWANCE})
    app.click("Review quote")
    app.expect("Wallet amount per invoice")
    assert term(app, "Plotting price") == TOTAL + " TXCH"
    assert term(app, "Wallet amount per invoice") == DEPOSIT + " TXCH"
    return read_invoice(app, DEPOSIT)


def read_invoice(app, amount):
    confirm(app, "Reserve work")
    app.expect("Fund this order")
    assert app.js("return document.querySelector('dialog h2.mint').innerText") == amount + " TXCH"
    invoice = app.js("""
        const label = Array.from(document.querySelectorAll('dialog strong')).find(s=>s.innerText==='Send to');
        return label.nextElementSibling.innerText.trim();
    """)
    assert invoice.startswith("txch1")
    assert not app.js("""
        return Array.from(document.querySelectorAll('dialog pre')).some(p=>p.textContent.includes(arguments[0]));
    """, invoice)
    order = term(app, "Order ID")
    assert re.fullmatch("[0-9a-f]{64}", order)
    return order, invoice


def stop_before_payment(app, invoice):
    app.click("Stop safely")
    app.click("Stop safely")
    app.click("Activity", "nav")
    app.wait(lambda: app.js("""
        const row = Array.from(document.querySelectorAll('main button.row')).find(b =>
            b.innerText.includes('market hire') && b.innerText.includes('Stopped'));
        if (!row) return false;
        row.click();
        return true;
    """))
    app.wait(lambda: app.js("return document.querySelector('dialog .tag')?.innerText==='Stopped'"))
    assert not app.js("return document.querySelector('dialog').textContent.includes(arguments[0])", invoice)
    app.click("Close dialog")


def resume_paid(app, node, order, coin):
    buyer = {**node, "profile": "buyer", "orderId": order}
    app.action("market status")
    app.enter({**buyer, "chain": "yes"})
    app.click("Read orders")
    app.expect("Confirmed · unspent")
    assert term(app, "Coin ID") == coin
    app.click("Continue order")
    check_fields(app, buyer)
    app.click("Continue")
    confirm(app, "Continue order")

    def completed():
        delivered, repeated = app.js("""
            const text = document.querySelector('dialog').innerText;
            return [text.includes('Delivery complete'), text.includes('Copy address')];
        """)
        assert not repeated, "Resume requested a second payment"
        return delivered

    app.wait(completed, 90)


def check_delivery(app, node, order, invoice, coin, fill=False):
    app.expect("Delivery complete", 90)
    assert term(app, "Receipts acknowledged") == ("2" if fill else "1")
    assert not app.js("return document.querySelector('dialog').textContent.includes(arguments[0])", invoice)
    app.click("Check on node")
    check_fields(app, {**node, "profile": "buyer", "orderId": order, "chain": "yes"})
    app.click("Read orders")
    app.expect("Confirmed · unspent")
    assert term(app, "Coin ID") == coin
    assert int(term(app, "Full proofs checked")) > 0
    if fill:
        assert term(app, "Members accepted by fill") == "2"
        assert term(app, "Per member") == RATE + " TXCH"
    else:
        assert term(app, "Files saved") == "1"
        assert term(app, "Per file") == TOTAL + " TXCH"
        assert term(app, "Per member") == RATE + " TXCH"
    app.click("Close dialog")


def settle(app, lab, seller, coin):
    app.action("market status")
    app.enter({**seller, "chain": "yes"})
    app.click("Read orders")
    app.expect("Confirmed · unspent")
    app.click("Review payout")
    check_fields(app, {**seller, "coin": coin, "submit": "yes"})
    app.click("Review transaction")
    app.expect("Review · payout")
    app.expect("Submit directly to your test node")
    reject_stale(app, lab, "Submit claim", "Nothing was submitted")
    check_fields(app, {**seller, "coin": coin, "submit": "yes"})
    app.click("Review transaction")
    app.expect("Review · payout")
    assert term(app, "To provider") == TOTAL + " TXCH"
    assert term(app, "To buyer") == ALLOWANCE + " TXCH"
    assert term(app, "Total network fees") == "0 TXCH"
    assert term(app, "Coin ID") == coin and not lab.chain.submitted
    confirm(app, "Submit claim")
    app.expect("Submitted · payout")
    app.click("Check on node")
    check_fields(app, {**seller, "chain": "yes"})
    app.click("Read orders")
    app.expect("Review higher fee")
    bundle, = lab.chain.submitted
    assert term(app, "Coin ID") == coin and term(app, "Pending transaction") == bundle.name().hex()
    assert not app.js("return document.querySelector('dialog').innerText.includes('Settled')")
    app.click("Close dialog")


def check_settled(app, seller, coin):
    app.action("market status")
    app.enter({**seller, "chain": "yes"})
    app.click("Read orders")
    app.expect("Settled")
    assert term(app, "Coin ID") == coin and term(app, "To provider") == TOTAL + " TXCH"
    assert term(app, "To buyer") == ALLOWANCE + " TXCH"
    app.click("Close dialog")


def reserve_fill(app, sim, buyer, directory):
    app.action("status")
    app.enter({"job": directory})
    app.click("Check status")
    app.expect("Saved progress")
    assert term(app, "Files published") == "0"
    app.click("Close dialog")

    select_provider(app, buyer, "Hire for a fill")
    check_fields(app, {"fill": directory})
    assert not app.js("return !!document.getElementById('field-out')")
    app.enter({"members": 2, "budget": TOTAL, "refund": sim.address(sim.BUYER)})
    app.click("Review quote")
    app.expect("Members for fill")
    assert term(app, "Members for fill") == "Up to 2"
    assert term(app, "Wallet amount per invoice") == TOTAL + " TXCH"
    return read_invoice(app, TOTAL)


async def hire_for_fill(app, lab, sim, node):
    buyer = await asyncio.to_thread(offer, app, sim, node)
    # Share only the temporary controller's private handoff directory.
    lab.env["XDG_STATE_HOME"] = os.environ["XDG_STATE_HOME"]
    directory, farm, _ = await lab.start_farm("gui", groups=1, members=2, pace="unlimited", remote=True)
    order, address = await asyncio.to_thread(reserve_fill, app, sim, buyer, directory)
    assert not list(directory.glob("*.gplot"))
    async with lab.chain.lock:
        deposit = await lab.chain.fund(sim.decode_puzzle_hash(address), 246)
    await asyncio.to_thread(check_delivery, app, node, order, address, deposit.name().hex(), fill=True)
    assert (await lab.finish(farm)).count("Accepted hired member") == 2
    path, = directory.glob("*.gplot")
    await lab.verify_farm_group(path, 2)
    assert len(lab.chain.submitted) == 1


def check_lending_directory(app, link):
    """Public lookup must be explicit and keep the worker draft and seller route separate."""
    app.click("Paid compute", "nav")
    app.click("Profile & network", "main")
    assert app.js("""
        const network = document.querySelector('main form select');
        network.value = 'simulator';
        network.dispatchEvent(new Event('change', {bubbles: true}));
        return network.value === 'simulator';
    """)
    app.click("Apply to new actions", "main")
    app.click("Pools & rooms", "main")
    app.wait(lambda: app.js("""
        return [...document.querySelectorAll('main strong')].some(el => el.innerText.trim() === 'Simulator')
    """))
    app.click("Find pools", "main")
    app.expect("Live public pools")
    app.click("Check relay")
    app.expect("Check relay connectivity")
    check_fields(app, {"network": "simulator", "source": link})
    app.click("Continue")
    app.expect("Relay verified")
    app.click("Close dialog")

    app.action("compute discover")
    app.enter({"interface": "lo"})
    app.click("Search for pools")
    app.expect("Saved and nearby pools")
    app.expect("Find paid pools")
    app.click("Close dialog")

    app.action("compute join")
    # Prove the app is in the simulator before starting a directory lookup.
    app.expect("Simulator · saved directories only")
    app.disclose("Resource limits")
    app.enter({"offer-cpus": 2})
    app.click("Find paid pools")
    app.expect("Live public pools")
    app.expect("Sell here")
    assert not app.js("return document.querySelector('dialog').innerText.includes('Continue')")
    app.click("Back to volunteer setup")
    check_fields(app, {"pool": "", "offer-cpus": 2})
    app.click("Find paid pools")
    app.click("Sell here")
    app.expect("Check this device")
    app.expect("Public pool · Anyone can see your offer")
    app.click("Change pool")
    check_fields(app, {"network": "simulator", "profile": "default", "pool": link})
    app.enter({"pool": "private-room"})
    assert not app.js("return document.querySelector('dialog').innerText.includes('Anyone can see your offer')")
    app.click("Cancel")


def choose_route(app, search, label):
    app.click(search)
    app.wait(lambda: app.js("""
        const row = [...document.querySelectorAll('dialog button.row')].find(
            b => b.getClientRects().length && b.innerText.includes(arguments[0]));
        if (!row) return false;
        row.click();
        return true;
    """, label))


def check_paid_sources(app, link):
    app.click("Buy", "main")
    app.click("Help my fill", "main")
    app.enter({"members": 2, "budget": TOTAL})
    choose_route(app, "Find paid pools", "Use pool")
    app.expect("Change pool")
    check_fields(app, {"sources": link, "members": 2, "budget": TOTAL, "network": "simulator"})
    app.enter({"fill": ""})
    app.click("Review quote")
    app.expect("Choose the folder of a running fill")
    app.click("Compare offers")
    app.expect("No offers right now")
    app.click("Buy complete files")
    app.enter({"out": "/delivery", "groups": 3})
    app.click("Help a running fill")
    check_fields(app, {"members": 2, "budget": TOTAL, "sources": link})
    assert not app.js("return !!document.getElementById('field-out')")
    app.click("Buy complete files")
    check_fields(app, {"out": "/delivery", "groups": 3, "budget": TOTAL, "sources": link})
    assert not app.js("return !!document.getElementById('field-members')")
    app.click("Change pool")
    choose_route(app, "Saved pools", "friends")
    app.expect("Private room")
    check_fields(app, {"sources": "friends", "budget": TOTAL})
    app.click("Change profile")
    app.enter({"profile": "other"})
    app.click("Back to setup")
    check_fields(app, {"profile": "other", "sources": "", "budget": TOTAL})
    app.expect("Select a source again")
    app.click("Cancel")

    for command, key in (("offers", "sources"), ("room", "source"), ("earn", "pool"),
                         ("check", "source"), ("save", "privateLink")):
        app.action("market " + command)
        choose_route(app, "Find paid pools", "Use pool")
        app.expect("Change pool")
        check_fields(app, {key: link, "network": "simulator", "profile": "default"})
        if command == "earn":
            # A local check cannot advertise, accept work or settle payments,
            # even if we switched to it while setting up a public listing.
            app.enter({"devices": "cpu", "continuous": "yes", "check": "yes"})
            app.expect("Test this computer without listing it")
            assert not app.js("return !!document.getElementById('field-pool')")
            app.enter({"check": ""})
            check_fields(app, {"pool": link, "continuous": "yes"})
            app.enter({"check": "yes"})
            app.click("Check this device")
            app.expect("Device and temporary space checked")
            app.expect("No offer was listed")
            assert not app.js("return document.querySelector('dialog').innerText.includes('Publish offer')")
            app.click("Close dialog")
        else:
            app.click("Cancel")
    app.action("market forget")
    choose_route(app, "List saved names", "garden")
    check_fields(app, {"alias": "garden"})
    app.click("Cancel")
    app.click("Sell", "main")
    app.click("Check hardware only", "main")
    app.expect("Test this computer without listing it")
    assert not app.js("return document.querySelector('dialog').innerText.includes('Find paid pools')")
    app.click("Cancel")


def check_inline_offers(app, link):
    app.click("Buy", "main")
    app.click("Public offers", "main")
    app.expect("Provider offers")
    app.expect(RATE)
    app.click("Close dialog")
    for label, field in (("Help my fill", "members"), ("Buy plot files", "groups")):
        app.click(label, "main")
        app.enter({"budget": TOTAL, field: 2, "max-price": TOTAL})
        choose_route(app, "Find paid pools", "Use pool")
        app.click("Compare offers")
        app.wait(lambda: app.js("""
            const row = document.querySelector('dialog button.row.offer');
            if (!row?.innerText.includes(arguments[0])) return false;
            row.click();
            return true;
        """, RATE))
        app.click("Choose seller")
        app.expect("Use any matching seller")
        check_fields(app, {"budget": TOTAL, field: 2, "sources": link, "max-price": TOTAL})
        assert app.js("return !!document.getElementById('field-provider').value")
        app.click("Use any matching seller")
        check_fields(app, {"provider": "", "max-price": TOTAL})
        app.click("Cancel")


async def main(binaries):
    spec = importlib.util.spec_from_file_location("market_simulator", Path(__file__).with_name("market-simulator.py"))
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    async with sim.lab_for(binaries / "xchplot2") as lab:
        destination = lab.folder / "buyer plots"
        destination.mkdir()
        node = {"network": "simulator", "chia-root": lab.folder, "chia-executable": lab.shim}
        with controller(binaries, lab.folder, lab.env), launch(binaries / "xchplot2-gui") as app:
            # The simulator serves RPCs on this event loop while WebDriver waits.
            order, invoice = await asyncio.to_thread(reserve, app, lab, sim, node, destination)
            assert not list(destination.iterdir())
            # A wallet can confirm a payment while the buyer is offline.
            await asyncio.to_thread(stop_before_payment, app, invoice)
            async with lab.chain.lock:
                deposit = await lab.chain.fund(sim.decode_puzzle_hash(invoice), 500_000_246)
            coin = deposit.name().hex()
            await asyncio.to_thread(resume_paid, app, node, order, coin)
            await asyncio.to_thread(check_delivery, app, node, order, invoice, coin)
            path, = destination.glob("*.gplot")
            await lab.verify_farm_group(path, 2)
            seller = {**node, "profile": "seller", "orderId": order}
            lab.chain.wait_for_block = True
            await asyncio.to_thread(settle, app, lab, seller, coin)
            lab.chain.wait_for_block = False
            async with lab.chain.lock:
                await lab.chain.farm(7)
            await asyncio.to_thread(check_settled, app, seller, coin)
            bundle, = lab.chain.submitted
            spend, = bundle.coin_spends
            assert spend.coin == deposit
            rows = await lab.chain.client.get_coin_records_by_parent_ids([deposit.name()])
            assert {r.coin.puzzle_hash: r.coin.amount for r in rows} == {sim.SELLER: 246, sim.BUYER: 500_000_000}
            await hire_for_fill(app, lab, sim, node)
            board = await lab.start("garden", "pool", "--public")
            link = await lab.read(board, "Pool link")
            await lab.run("default", "save", "garden", "--directory", link)
            await lab.run("default", "room", "friends", link)
            await asyncio.to_thread(check_lending_directory, app, link)
            await asyncio.to_thread(check_paid_sources, app, link)
            seller = await lab.start("inline", "earn", "--pool", link, "--price", RATE, "--max-members", 2,
                                     "--devices", "cpu", "--payout", sim.address(sim.SELLER))
            await lab.read(seller, "Joining pool")
            for _ in range(20):
                if "per member" in await lab.run("default", "offers", link):
                    break
                await asyncio.sleep(0.1)
            else:
                raise AssertionError("The test seller did not join")
            await asyncio.to_thread(check_inline_offers, app, link)
            await lab.pause_provider(seller)
            assert len(lab.chain.submitted) == 1
    print("Native seller, reviews, recovery, delivery, payout, hired fill and paid pool discovery passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    asyncio.run(main(parser.parse_args().package.resolve() / "bin"))
