type Tour = { title: string; icon: string; steps: [string, string, string][] };
export const tours: Tour[] = [
  {
    title: 'Fill a farm',
    icon: 'drives',
    steps: [
      [
        'Choose the parent folder',
        'Cedar Farm has twelve mounted drives. Selecting the parent finds eligible mounts. Directory only would use the parent itself.',
        'Review 12 drives',
      ],
      [
        'Check the plan',
        'The planner estimates how much fits after headroom. Check target paths, collection policy and scratch before committing. Existing plots stay in place.',
        'Start example fill',
      ],
      [
        'Count work on disk',
        'Workers can deliver several members while a group is being assembled. Published groups are the ones you can use.',
        'See the overview',
      ],
    ],
  },
  {
    title: 'Replot with a spare drive',
    icon: 'swap',
    steps: [
      [
        'Check the source inventory',
        'Start with disposable test data. Replot can retire original files. Ordinary fill never gives that permission.',
        'Rehearse replacement',
      ],
      [
        'Protect farming capacity',
        'Cedar Farm has a spare drive. The rehearsal needs no early deletions. Review the minimum retained capacity and any files that could go first.',
        'Review one replacement',
      ],
      [
        'Wait for acknowledgment',
        'The new file is published. Retirement waits for the configured verification and farming confirmation. If recognition fails, restore the harvester first.',
        'Return to overview',
      ],
    ],
  },
  {
    title: 'Add a worker',
    icon: 'workers',
    steps: [
      [
        'Start on the machine with drives',
        'An ordinary fill can create a pool. Choose a restricted enrollment policy first on a shared network.',
        'Switch to the worker',
      ],
      [
        'Match the pool and set limits',
        'On Nova, open Lend this device. Match Cedar Farm’s pool ID and offer one GPU only when idle. The worker receives no management access.',
        'Join the example pool',
      ],
      [
        'Check delivery',
        'Registration confirms that the broker sees Nova. Delivery confirms that results reached the plotter. The plotter waits for suitable work before assigning more.',
        'See worker share',
      ],
    ],
  },
  {
    title: 'Lend a phone',
    icon: 'phone',
    steps: [
      [
        'Make a private worker link',
        'In Workers, choose Add worker and Connect a phone. Select a broker for real work. A practice link performs a small test instead.',
        'Scan example code',
      ],
      [
        'Keep the phone available',
        'Use the same Wi-Fi, plug in the charger and keep the lending screen visible. Match requests before allowing work.',
        'Lend one CPU thread',
      ],
      [
        'Handle an interruption',
        'If the phone sleeps or loses Wi-Fi, other workers can continue. Check the accepted result before reconnecting. Pair separately to manage a farm.',
        'Return to overview',
      ],
    ],
  },
  {
    title: 'Buy extra compute',
    icon: 'bag',
    steps: [
      [
        'Set a member and price limit',
        'A normal fill spends nothing. In Paid compute, choose Help my fill and select the destination of a running job.',
        'Compare example offers',
      ],
      [
        'Check the deposit',
        'Birch offers 12 members at 0.0008 TXCH each. The price is 0.0096 TXCH, plus a funding fee and separate closing allowance. Check the refund address before using the wallet.',
        'Simulate a deposit',
      ],
      [
        'Track accepted work',
        'Funding must be confirmed before plotting. Proof checks and signed receipts determine what the provider can claim. Watch publication separately in Plot jobs.',
        'View example offers',
      ],
    ],
  },
  {
    title: 'Sell spare compute',
    icon: 'gpu',
    steps: [
      [
        'Include transfer time',
        'Measure time through assembly. Add upload speed, power and energy costs. The calculator estimates a rate without listing this computer.',
        'Set an example price',
      ],
      [
        'Bound your offer',
        'Start with one small prepaid order. Check the asset ID, payout address, memory and member limits. Choose Continuous only when ready to keep accepting work.',
        'Simulate delivery',
      ],
      [
        'Review receipts',
        'A buyer can withhold a receipt. Check accepted work and settlement in Orders. Stop the offer when the computer is needed elsewhere.',
        'View example offers',
      ],
    ],
  },
  {
    title: 'Recover an order',
    icon: 'receipt',
    steps: [
      [
        'Look up the same order',
        'A deposit was sent but the connection dropped. Check the saved order and the node before sending any more funds.',
        'Inspect example deposit',
      ],
      [
        'Resume the original exchange',
        'The deposit is confirmed. Resume the order to reconcile deliveries and missing receipts. A seller can claim previously accepted work.',
        'Reconcile receipts',
      ],
      [
        'Check any remaining balance',
        'Undo is only available during the opening window. Review expired, incorrect or duplicate deposits for a refund. Confirm the exact coin before submitting.',
        'View example orders',
      ],
    ],
  },
  {
    title: 'Recover a job',
    icon: 'folder',
    steps: [
      [
        'Wait for the pause',
        'Cedar Farm needs to reconnect a drive. Pause job takes effect at a safe checkpoint. Wait for the writer to stop before disconnecting a drive.',
        'Open the saved job',
      ],
      [
        'Open the existing destination',
        'Use Open job to read the saved state. The controller can reconnect while a writer continues. A saved reading may be older than the progress on disk.',
        'Check example drive',
      ],
      [
        'Reconnect the right drive',
        'A missing mount can leave an empty directory in its place. Restore the original mount. If you moved the data yourself, use Update saved location.',
        'Inspect the restored copy',
      ],
      [
        'Continue safely',
        'Check which files are still missing. Review repair options for lost data. If no writer is active, continue from saved progress.',
        'Return to overview',
      ],
    ],
  },
];
