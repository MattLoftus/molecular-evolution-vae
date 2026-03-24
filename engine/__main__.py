"""
CLI entry point for latent-space molecular evolution.

Commands:
    python -m engine data-prep      Download and prepare ChEMBL data
    python -m engine train          Train the SMILES VAE
    python -m engine test-vae       Quick VAE quality tests
    python -m engine evolve         Run latent-space GA evolution
    python -m engine serve          Start HTTP API server
    python -m engine live           Start WS + HTTP for live evolution
"""

import argparse
import sys


def cmd_data_prep(args):
    from .data_prep import run_pipeline
    run_pipeline(max_len=args.max_len)


def cmd_train(args):
    from .train_vae import train
    train(
        epochs=args.epochs,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        kl_warmup=args.kl_warmup,
        decoder_hidden=args.hidden,
        decoder_layers=args.layers,
        max_len=args.max_len,
        checkpoint_every=args.checkpoint_every,
        subset=args.subset,
        word_dropout=args.word_dropout,
    )


def cmd_evolve(args):
    from .evolver import EvolutionConfig, run_campaign
    config = EvolutionConfig(
        run_name=args.name,
        population_size=args.pop,
        num_generations=args.gens,
        crossover_prob=args.crossover,
        noise_scale=args.noise_scale,
        mutation_prob=args.mutation_prob,
        weight_qed=args.w_qed,
        weight_sa=args.w_sa,
        weight_novelty=args.w_novelty,
        weight_binding=args.w_binding,
        target_name=args.target,
        dock_top_n=args.dock_top_n,
        dock_exhaustiveness=args.dock_exhaust,
        scaffold_hop=args.scaffold_hop,
    )
    run_campaign(config)


def cmd_test_vae(args):
    from .train_vae import load_trained_model
    from .tokenizer import SmilesTokenizer
    import torch
    from rdkit import Chem, RDLogger
    RDLogger.logger().setLevel(RDLogger.ERROR)

    model, tokenizer, device = load_trained_model()
    print(f"Model loaded: latent_dim={model.latent_dim}, device={device}")

    # Test 1: Random sampling validity
    print("\n--- Random Sampling ---")
    n = args.n_samples
    valid = 0
    with torch.no_grad():
        z = torch.randn(n, model.latent_dim, device=device)
        ids = model.decode_z(z)
        for i in range(n):
            smi = tokenizer.decode(ids[i].cpu().tolist())
            mol = Chem.MolFromSmiles(smi)
            if mol and mol.GetNumAtoms() > 0:
                valid += 1
                if valid <= 5:
                    print(f"  {smi}")
    print(f"Validity: {valid}/{n} ({valid/n:.1%})")

    # Test 2: Interpolation
    print("\n--- Interpolation ---")
    smi_a = 'c1ccccc1'  # benzene
    smi_b = 'c1ccncc1'  # pyridine
    with torch.no_grad():
        enc_a = torch.tensor([tokenizer.encode(smi_a)], dtype=torch.long, device=device)
        enc_b = torch.tensor([tokenizer.encode(smi_b)], dtype=torch.long, device=device)
        z_a = model.encode(enc_a)
        z_b = model.encode(enc_b)
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            z_interp = (1 - alpha) * z_a + alpha * z_b
            ids = model.decode_z(z_interp)
            smi = tokenizer.decode(ids[0].cpu().tolist())
            mol = Chem.MolFromSmiles(smi)
            valid_str = "✓" if mol else "✗"
            print(f"  α={alpha:.2f}: {smi} [{valid_str}]")

    # Test 3: Reconstruction
    print("\n--- Reconstruction ---")
    test_smiles = [
        'CC(=O)Oc1ccccc1C(=O)O',  # aspirin
        'CC(C)Cc1ccc(C(C)C(=O)O)cc1',  # ibuprofen
        'c1ccc(-c2ccccc2)cc1',  # biphenyl
    ]
    for smi in test_smiles:
        with torch.no_grad():
            enc = torch.tensor([tokenizer.encode(smi)], dtype=torch.long, device=device)
            mu, _ = model.encoder(enc)
            ids = model.decode_z(mu)
            decoded = tokenizer.decode(ids[0].cpu().tolist())
            match = "✓" if decoded == smi else "✗"
            print(f"  {match} {smi[:40]} → {decoded[:40]}")


def main():
    parser = argparse.ArgumentParser(description='Latent-Space Molecular Evolution')
    sub = parser.add_subparsers(dest='command')

    # data-prep
    p_data = sub.add_parser('data-prep', help='Download and prepare ChEMBL data')
    p_data.add_argument('--max-len', type=int, default=120)

    # train
    p_train = sub.add_parser('train', help='Train the SMILES VAE')
    p_train.add_argument('--epochs', type=int, default=50)
    p_train.add_argument('--latent-dim', type=int, default=256)
    p_train.add_argument('--batch-size', type=int, default=256)
    p_train.add_argument('--lr', type=float, default=1e-3)
    p_train.add_argument('--kl-warmup', type=int, default=20)
    p_train.add_argument('--hidden', type=int, default=501)
    p_train.add_argument('--layers', type=int, default=3)
    p_train.add_argument('--max-len', type=int, default=120)
    p_train.add_argument('--checkpoint-every', type=int, default=5)
    p_train.add_argument('--subset', type=int, default=0,
                         help='Use subset of training data for fast iteration')
    p_train.add_argument('--word-dropout', type=float, default=0.5,
                         help='Fraction of tokens to mask during teacher forcing (0-1)')

    # test-vae
    p_test = sub.add_parser('test-vae', help='Test VAE quality')
    p_test.add_argument('--n-samples', type=int, default=200)

    # evolve
    p_evolve = sub.add_parser('evolve', help='Run latent-space GA evolution')
    p_evolve.add_argument('--name', type=str, default='default')
    p_evolve.add_argument('--pop', type=int, default=100)
    p_evolve.add_argument('--gens', type=int, default=200)
    p_evolve.add_argument('--crossover', type=float, default=0.7)
    p_evolve.add_argument('--noise-scale', type=float, default=0.5)
    p_evolve.add_argument('--mutation-prob', type=float, default=0.8)
    p_evolve.add_argument('--w-qed', type=float, default=0.45)
    p_evolve.add_argument('--w-sa', type=float, default=0.35)
    p_evolve.add_argument('--w-novelty', type=float, default=0.20)
    p_evolve.add_argument('--w-binding', type=float, default=0.0)
    p_evolve.add_argument('--target', type=str, default='none')
    p_evolve.add_argument('--dock-top-n', type=int, default=0)
    p_evolve.add_argument('--dock-exhaust', type=int, default=8)
    p_evolve.add_argument('--scaffold-hop', action='store_true')

    # compare
    p_compare = sub.add_parser('compare', help='Compare latent GA vs SELFIES GA')
    p_compare.add_argument('--task', type=str, default='property',
                           choices=['property', 'egfr'])
    p_compare.add_argument('--pop', type=int, default=100)
    p_compare.add_argument('--gens', type=int, default=100)
    p_compare.add_argument('--seeds', type=int, default=3)

    # reinvent
    p_reinvent = sub.add_parser('reinvent', help='REINVENT-style RL fine-tuning')
    p_reinvent_sub = p_reinvent.add_subparsers(dest='reinvent_command')
    p_pretrain = p_reinvent_sub.add_parser('pretrain', help='Pre-train SMILES LM')
    p_pretrain.add_argument('--epochs', type=int, default=10)
    p_pretrain.add_argument('--batch-size', type=int, default=256)
    p_pretrain.add_argument('--subset', type=int, default=0)
    p_finetune = p_reinvent_sub.add_parser('finetune', help='RL fine-tune with docking')
    p_finetune.add_argument('--steps', type=int, default=500)
    p_finetune.add_argument('--batch-size', type=int, default=64)
    p_finetune.add_argument('--target', type=str, default='EGFR',
                            help='Docking target: none, EGFR, EGFR_all (multi-target)')
    p_finetune.add_argument('--exhaustiveness', type=int, default=4)
    p_finetune.add_argument('--lr', type=float, default=5e-5)
    p_finetune.add_argument('--sigma', type=float, default=60.0)
    p_finetune.add_argument('--checkpoint', type=str, default=None)
    p_finetune.add_argument('--scaffold-hop', action='store_true',
                            help='Penalize similarity to known EGFR inhibitors')
    p_sample = p_reinvent_sub.add_parser('sample', help='Sample molecules from model')
    p_sample.add_argument('--n', type=int, default=100)
    p_sample.add_argument('--temperature', type=float, default=1.0)

    # validate
    p_validate = sub.add_parser('validate', help='Publication validation pipeline')
    p_validate_sub = p_validate.add_subparsers(dest='validate_command')
    p_cv = p_validate_sub.add_parser('cross-validate', help='Cross-validate molecules')
    p_ms = p_validate_sub.add_parser('multi-seed', help='Multi-seed resistance RL')
    p_ms.add_argument('--seeds', type=int, default=5)
    p_ms.add_argument('--steps', type=int, default=200)
    p_ms.add_argument('--batch-size', type=int, default=8)
    p_ts = p_validate_sub.add_parser('two-stage', help='C797S-first two-stage RL')
    p_ts.add_argument('--stage1-steps', type=int, default=100)
    p_ts.add_argument('--stage2-steps', type=int, default=150)
    p_ts.add_argument('--batch-size', type=int, default=8)

    # serve (placeholder)
    p_serve = sub.add_parser('serve', help='Start HTTP API server')

    args = parser.parse_args()

    if args.command == 'data-prep':
        cmd_data_prep(args)
    elif args.command == 'train':
        cmd_train(args)
    elif args.command == 'test-vae':
        cmd_test_vae(args)
    elif args.command == 'evolve':
        cmd_evolve(args)
    elif args.command == 'compare':
        from .compare import compare
        compare(task=args.task, pop_size=args.pop, n_gens=args.gens, n_seeds=args.seeds)
    elif args.command == 'reinvent':
        if args.reinvent_command == 'pretrain':
            from .reinvent import pretrain
            pretrain(epochs=args.epochs, batch_size=args.batch_size, subset=args.subset)
        elif args.reinvent_command == 'finetune':
            from .reinvent import finetune
            finetune(steps=args.steps, batch_size=args.batch_size, target=args.target,
                     lr=args.lr, sigma=args.sigma, exhaustiveness=args.exhaustiveness,
                     checkpoint=args.checkpoint, scaffold_hop=args.scaffold_hop)
        elif args.reinvent_command == 'sample':
            from .reinvent import sample_molecules
            sample_molecules(n=args.n, temperature=args.temperature)
        else:
            print("Usage: python -m engine reinvent {pretrain|finetune|sample}")
    elif args.command == 'serve':
        print("Serve command not yet implemented")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
