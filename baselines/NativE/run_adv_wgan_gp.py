import sys
import time
import torch
from mmkgc.config import Tester, WCGTrainerGP
from mmkgc.config.ValidSelector import ValidSelector, load_learnable, valid_only, write_record
from mmkgc.module.model import AdvRelRotatE
from mmkgc.module.loss import SigmoidLoss
from mmkgc.module.strategy import NegativeSamplingGP
from mmkgc.data import TrainDataLoader, TestDataLoader
from mmkgc.adv.modules import CombinedGenerator

from args import get_args

if __name__ == "__main__":
    args = get_args()
    print(args)
    if (args.skip_test or args.best_ckpt or args.record) and args.select_on != "valid":
        sys.exit("-skip_test 1 / -best_ckpt / -record need -select_on valid")
    if args.valid_only and (not args.record or args.test_only):
        sys.exit("-valid_only needs -record <json> and no -test_only")
    # set the seed
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # dataloader for training
    train_dataloader = TrainDataLoader(
        in_path="./benchmarks/" + args.dataset + '/',
        batch_size=args.batch_size,
        threads=8,
        sampling_mode="normal",
        bern_flag=1,
        filter_flag=1,
        neg_ent=args.neg_num,
        neg_rel=0
    )
    # dataloader for test
    test_dataloader = TestDataLoader(
        "./benchmarks/" + args.dataset + '/', "link", False)
    img_emb = torch.load('./embeddings/' + args.dataset + '-visual.pth', weights_only=False)
    text_emb = torch.load('./embeddings/' + args.dataset + '-textual.pth', weights_only=False)
    # define the model
    kge_score = AdvRelRotatE(
        ent_tot=train_dataloader.get_ent_tot(),
        rel_tot=train_dataloader.get_rel_tot(),
        dim=args.dim,
        margin=args.margin,
        epsilon=2.0,
        img_emb=img_emb,
        text_emb=text_emb
    )
    print(kge_score)
    if args.valid_only:
        # [Geometry-MMKG] evaluation protocol: no training, no test; one validation pass of saved weights
        load_learnable(kge_score, args.valid_only)
        kge_score.cuda()
        valid_only(args.record, ValidSelector("./benchmarks/" + args.dataset + '/', every=args.valid_steps,
                                              max_triples=args.valid_max, seed=args.seed, batch=args.valid_batch),
                   kge_score)
        sys.exit(0)
    # define the loss function
    model = NegativeSamplingGP(
        model=kge_score,
        loss=SigmoidLoss(adv_temperature=args.adv_temp),
        batch_size=train_dataloader.get_batch_size(),
        regul_rate=0.00001
    )
    
    adv_generator = CombinedGenerator(
        noise_dim=64,
        structure_dim=2*args.dim,
        img_dim=2*args.dim
    )
    # train the model
    trainer = WCGTrainerGP(
        model=model,
        data_loader=train_dataloader,
        train_times=args.epoch,
        alpha=args.learning_rate,
        use_gpu=True,
        opt_method='Adam',
        generator=adv_generator,
        lrg=args.lrg,
        mu=args.mu
    )

    if args.test_only:
        # no training: load the weights saved by -best_ckpt, then test once
        load_learnable(kge_score, args.test_only)
    else:
        if args.select_on == "valid":
            trainer.valid_selector = ValidSelector("./benchmarks/" + args.dataset + '/', every=args.valid_steps,
                                                   patience=args.patience, max_triples=args.valid_max, seed=args.seed,
                                                   batch=args.valid_batch)
        t0 = time.time()
        trainer.run()  # with select_on=valid the best-validation weights are restored here
        seconds = time.time() - t0
        if args.best_ckpt:
            trainer.valid_selector.save_best(args.best_ckpt)
        if not args.skip_test:
            kge_score.save_checkpoint(args.save)
            kge_score.load_checkpoint(args.save)

    # test the model
    tested = bool(args.test_only) or not args.skip_test
    mismatch = 0.0
    if tested:
        tester = Tester(model=kge_score, data_loader=test_dataloader, use_gpu=True)
        tester.run_link_prediction(type_constrain=False, rank_file=args.rank_file or None)
        mismatch = tester.rank_mismatch
    if args.record and not args.test_only:
        write_record(args.record, trainer.valid_selector,
                     {"epochs": args.epoch, "seconds": seconds, "tested": tested, "args": vars(args)})
    if mismatch > 1e-4:
        sys.exit(4)  # rank files and record are written; the queue stops on exit code 4
