from email.generator import Generator
import torch
import mmkgc
from mmkgc.config import Trainer, Tester
from mmkgc.config.ValidSelector import ValidSelector, load_learnable, valid_only, write_record
from mmkgc.module.model import AdvMixRotatE
from mmkgc.module.loss import MarginLoss, SigmoidLoss
from mmkgc.module.strategy import NegativeSampling
from mmkgc.data import TrainDataLoader, TestDataLoader
from torchlight import initialize_exp, get_dump_path
from args import get_args
import os.path as osp
import os
import pdb
import sys
import time

if __name__ == "__main__":
    args = get_args()
    if (args.skip_test or args.best_ckpt or args.record) and args.select_on != "valid":
        sys.exit("-skip_test 1 / -best_ckpt / -record need -select_on valid")
    if args.resume and (args.select_on != "valid" or args.test_only or args.valid_only):
        sys.exit("-resume is for training with -select_on valid")
    if args.valid_only and (not args.record or args.test_only):
        sys.exit("-valid_only needs -record <json> and no -test_only")
    this_dir = osp.dirname(__file__)
    # change
    data_root = osp.abspath(osp.join(this_dir, '..', '..', 'data', ''))
    data_path = osp.join(data_root, args.data_path)
    args.dump_path = osp.join(data_path, args.dump_path)
    save_path = osp.join(data_path, "checkpoint")
    
    if not osp.exists(save_path):
        os.makedirs(save_path, exist_ok=True)

    args.save = osp.join(save_path, args.save)
    args.exp_name = f"{args.exp_name}-{args.dataset}"

    logger = initialize_exp(args)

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
        "./benchmarks/" + args.dataset + '/', "link")
    img_emb = torch.load('./embeddings/' + args.dataset + '-visual.pth')
    text_emb = torch.load('./embeddings/' + args.dataset + '-textual.pth')
    # pdb.set_trace()
    # define the model
    kge_score = AdvMixRotatE(
        args=args,
        ent_tot=train_dataloader.get_ent_tot(),
        rel_tot=train_dataloader.get_rel_tot(),
        dim=args.dim,
        margin=args.margin,
        epsilon=2.0,
        img_emb=img_emb,
        text_emb=text_emb
    )
    # print(kge_score)
    logger.info(kge_score)
    if args.valid_only:
        # [Geometry-MMKG] evaluation protocol: no training, no test; one validation pass of saved weights
        load_learnable(kge_score, args.valid_only)
        kge_score.cuda()
        valid_only(args.record, ValidSelector("./benchmarks/" + args.dataset + '/', every=args.valid_steps,
                                              max_triples=args.valid_max, seed=args.seed, log=logger.info,
                                              batch=args.valid_batch), kge_score)
        sys.exit(0)
    # pdb.set_trace()
    # define the loss function
    model = NegativeSampling(
        model=kge_score,
        loss=SigmoidLoss(adv_temperature=args.adv_temp),
        batch_size=train_dataloader.get_batch_size(),
    )

    # train the model
    trainer = Trainer(
        args=args,
        logger=logger,
        model=model,
        data_loader=train_dataloader,
        train_times=args.epoch,
        alpha=args.learning_rate,
        use_gpu=True,
        opt_method='Adam',
        train_mode='normal',
        save_steps=100,
        checkpoint_dir=args.save
    )

    if args.test_only:
        # no training and no <save>-MRR<x> reload: load the weights saved by -best_ckpt, then test once
        load_learnable(kge_score, args.test_only)
    else:
        if args.select_on == "valid":
            trainer.valid_selector = ValidSelector("./benchmarks/" + args.dataset + '/', every=args.valid_steps,
                                                   patience=args.patience, max_triples=args.valid_max,
                                                   seed=args.seed, log=logger.info, batch=args.valid_batch)
        t0 = time.time()
        trainer.run()  # with select_on=valid: best-validation weights; MRR in the file name is VALID MRR
        seconds = trainer.resume.seconds() if trainer.resume else time.time() - t0  # all sessions of the run
        if args.best_ckpt:
            trainer.valid_selector.save_best(args.best_ckpt)
        if not args.skip_test:
            save_dir = f"{args.save}-MRR{trainer.Loss_log.get_acc()}"
            if not osp.exists(save_dir):
                # kge_score.save_checkpoint(save_dir)
                torch.save(trainer.best_model_wts, f"{args.save}-MRR{trainer.Loss_log.get_acc()}")
            kge_score.load_checkpoint(save_dir)

    # test the model
    tested = bool(args.test_only) or not args.skip_test
    mismatch = 0.0
    if tested:
        tester = Tester(model=kge_score, data_loader=test_dataloader, use_gpu=True)
        mrr, mr, hit10, hit3, hit1 = tester.run_link_prediction(type_constrain=False, rank_file=args.rank_file or None)
        mismatch = tester.rank_mismatch
        logger.info(f"mrr:{mrr},	 mr:{mr},	 hit10:{hit10},	 hit3:{hit3},	 hit1:{hit1}")
        logger.info(f"{mrr}	{mr}	{hit10}	{hit3}	{hit1}")
    if args.record and not args.test_only:
        write_record(args.record, trainer.valid_selector,
                     {"epochs": args.epoch, "seconds": seconds, "tested": tested, "args": vars(args),
                      "resumed_at": trainer.resume.resumed_at if trainer.resume else []})
    logger.info(" -------------------- finish! -------------------- ")
    if mismatch > 1e-4:
        sys.exit(4)  # rank files and record are written; the queue stops on exit code 4
