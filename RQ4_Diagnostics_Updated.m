function summary=RQ4_Diagnostics_Updated(mode,outputDir,archiveFile)
% Mixing and class-support diagnostics at updated states (Table H.6).
arguments
    mode (1,:) char {mustBeMember(mode,{'full','archive'})} = 'full'
    outputDir (1,:) char = ''
    archiveFile (1,:) char = ''
end
sourceDir=fileparts(mfilename('fullpath'));
if isempty(outputDir), outputDir=fullfile(sourceDir,'results','DiagnosticsUpdated',mode); end
if ~isfolder(outputDir), mkdir(outputDir); end
[~,attributes]=fileattrib(outputDir);
outputDir=attributes.Name;
if strcmp(mode,'archive')
    assert(isfile(archiveFile),'RQ4:Archive','Pass a local state_diagnostics.csv file as the third argument.');
    states=readtable(archiveFile,'TextType','string');
    cfg=struct('dataFiles',{{'DBS.csv','MPG.csv','CPU.csv','ESL.csv'}}, ...
        'rounds',3,'batchSize',3,'numRepeats',30);
    summary=writeSummary(states,cfg,outputDir);
    return;
end
if isempty(archiveFile)
    archiveFile=fullfile(sourceDir,'results','NsActiveLearning','full','paired_results.mat');
end
assert(isfile(archiveFile),'RQ4:Archive','Run RQ4_Ns_ActiveLearning first or pass its paired_results.mat as the third argument.');
archive=load(archiveFile,'jobs','protocol');
cfg=archive.protocol.Configuration;
defaultIndex=find(archive.protocol.SampleSizes==2000);
assert(strcmp(archive.protocol.Mode,'full') && isscalar(defaultIndex) && ...
    strcmp(archive.protocol.Strategy.Name,'AVG--TP--TC') && ...
    cfg.nChains==4 && cfg.burnIn==100 && cfg.chainDraws==200000 && ...
    cfg.rounds==3 && cfg.batchSize==3 && cfg.numRepeats==30 && ...
    numel(cfg.dataFiles)==4 && numel(archive.jobs)==120 && cfg.useMexSampler, ...
    'RQ4:Archive','Expected the full retained-sample sensitivity results.');
cfg.Ns=2000;
cfg.queue=[];
cfg.verbose=false;
cfg.displayDetails=false;
cfg.computeCheckpoints=false;
cfg.rhatLimit=1.01;
cfg.essMinimum=400;
cfg.supportMCSETarget=0.02;
cfg.chainSeed=271832;

assert(exist('har_chord_mex','file')==3,'RQ4:Sampler','The C/MEX sampler is required.');
assert(exist('linprog','file')==2,'RQ4:Solver','Optimization Toolbox is required.');
tasks=1:(numel(archive.jobs)*cfg.rounds);
workers=16;
pool=gcp('nocreate');
if isempty(pool)
    cluster=parcluster('local');
    cluster.NumWorkers=max(cluster.NumWorkers,workers);
    jobDir=fullfile(outputDir,'parallel');
    if ~isfolder(jobDir), mkdir(jobDir); end
    cluster.JobStorageLocation=jobDir;
    pool=parpool(cluster,workers);
    poolCleanup=onCleanup(@()delete(pool));
end
assert(~isa(pool,'parallel.ThreadPool') && pool.NumWorkers==workers, ...
    'RQ4:Workers','The full experiment requires 16 process workers.');
spmd
    addpath(sourceDir);
    runShard(tasks(labindex:numlabs:end),archive,cfg,defaultIndex,sourceDir,outputDir);
end
summary=summarizeCheckpoints(tasks,archive,cfg,defaultIndex,outputDir);
end

function runShard(tasks,archive,cfg,defaultIndex,sourceDir,outputDir)
kernelDir=tempname;
mkdir(kernelDir);
kernelCleanup=onCleanup(@()removeKernels(kernelDir));
prepareKernels(sourceDir,kernelDir);
addpath(kernelDir);
sampler=RQ4UpdatedSamplingKernel();
diagnose=RQ4UpdatedDiagnosticKernel();
inputs=cell(size(cfg.dataFiles));
for d=1:numel(inputs)
    [X,y]=sampler.ReadData(fullfile(sourceDir,'Datasets',cfg.dataFiles{d}));
    inputs{d}=struct('X',X,'y',y);
end
oldRng=rng;
rngCleanup=onCleanup(@()rng(oldRng));
oldThreads=maxNumCompThreads(1);
threadCleanup=onCleanup(@()maxNumCompThreads(oldThreads));
for task=tasks
    [job,round]=archivedState(archive,task,cfg,defaultIndex);
    file=checkpointFile(outputDir,job,round,cfg);
    if isfile(file)
        loadCheckpoint(file,job,round,cfg);
    else
        started=tic;
        record=diagnoseState(job,round,inputs{job.DatasetID},cfg,sampler,diagnose);
        record.Row.Seconds=toc(started);
        saveCheckpoint(file,outputDir,record);
        fprintf('%s repeat %02d after %d judgments, screen pass %d.\n', ...
            job.Dataset,job.Repeat,record.Row.Judgments,record.Row.ScreenPass);
    end
end
end

function record = diagnoseState(job,round,input,cfg,sampler,diagnose)
queries = vertcat(job.QueryIDs{1:round});
reference = sort([job.ReferenceIDs;queries]);
assert(numel(queries)==round*cfg.batchSize && all(ismember(queries,job.PoolIDs)) && ...
    numel(unique(reference))==numel(reference) && ~any(ismember(reference,job.TestIDs)), ...
    'RQ4:Membership','The archived queries do not define the expected updated information state.');
pool = setdiff(job.PoolIDs,queries,'stable');
labels = input.y(reference);
key = sprintf('%d:%d;',reshape([reference(:),labels(:)]',[],1));
seed = sampler.KeySeed(cfg.chainSeed,job.DatasetID,job.Repeat,key);
seeds = arrayfun(@(chain)sampler.KeySeed(seed,0,chain,'chain'),1:cfg.nChains);
assert(isempty(intersect(seeds,job.StateSeeds{round+1})), ...
    'RQ4:Seed','The diagnostic chains must use seeds distinct from the interaction.');

[region,lp] = sampler.MakeRegion(input.X(reference,:),labels,max(input.y),cfg);
[starts,~] = sampler.MakeStarts(region,seeds,cfg);
[region,~] = sampler.Prepare(region,starts,seeds,cfg);
one = struct('Dataset',job.Dataset,'X',input.X,'y',input.y,'PoolIDs',pool, ...
    'TestIDs',job.TestIDs,'Region',region);

% Changing storage to one draw per transition leaves the sampler trajectory
% unchanged. The existing diagnostic routine thins this chain for support.
storageCfg = cfg;
storageCfg.Ns = cfg.nChains*cfg.chainDraws;
chains = zeros(cfg.chainDraws,region.nVar,cfg.nChains);
audits = cell(1,cfg.nChains);
for chain = 1:cfg.nChains
    rng(seeds(chain),'twister');
    [chains(:,:,chain),audit] = sampler.Sample(region,starts(:,chain),storageCfg);
    assert(audit.StoredDraws==cfg.chainDraws && audit.StorageThin==1 && ...
        audit.ContinuousDraws==cfg.chainDraws && audit.BurnIn==cfg.burnIn, ...
        'RQ4:Storage','Expected every post-burn-in transition for the full-chain diagnostics.');
    audits{chain} = audit;
end
result = diagnose(chains,one,audits,cfg);
row=screenVaryingQuantities(result,input.X,pool,cfg);
row.Repeat = job.Repeat;
row.Judgments = round*cfg.batchSize;
row.RemainingCandidates = numel(pool);
row.ArchivedOMAE = job.OMAE(round);
row.OMAEMatchesArchive = abs(row.OMAE-row.ArchivedOMAE)<1e-12;
row.CertifiedRadius = region.radius;
record = struct('Row',row,'Identity',stateIdentity(job,round,cfg), ...
    'SamplingSeeds',seeds,'ReferenceLabels',labels,'PoolIDs',pool,'LP',lp,'Audit',result.Audit, ...
    'ParameterDiagnostics',result.ParameterDiagnostics,'SupportDiagnostics',result.SupportDiagnostics);
end

function row = screenVaryingQuantities(result,X,pool,cfg)
row = result.Row;
full = result.ParameterDiagnostics;
support = result.SupportDiagnostics;
fixed = pool(all(X(pool,:)==0,2) | all(X(pool,:)==1,2));
eligible = full.Status=="ok" & ~ismember(full.Variable,"U_object_"+string(fixed(:)));
validSupport = support.Status=="ok";
row.RawScreenPass = row.ScreenPass;
row.StructurallyConstantUtilities = numel(fixed);
row.MaxRhat = max(full.Rhat(eligible),[],'omitnan');
row.MinBulkESS = min(full.BulkESS(eligible),[],'omitnan');
row.MinTailESS = min(full.TailESS(eligible),[],'omitnan');
row.ConstantParameterCells = nnz(~eligible);
row.ScreenPass = any(eligible) && any(validSupport) && ...
    all(isfinite(full.Rhat(eligible)) & full.Rhat(eligible)<cfg.rhatLimit) && ...
    all(isfinite(full.BulkESS(eligible)) & full.BulkESS(eligible)>=cfg.essMinimum) && ...
    all(isfinite(full.TailESS(eligible)) & full.TailESS(eligible)>=cfg.essMinimum) && ...
    all(isfinite(support.Rhat(validSupport)) & support.Rhat(validSupport)<cfg.rhatLimit) && ...
    all(isfinite(support.MCSE(validSupport)) & support.MCSE(validSupport)<=cfg.supportMCSETarget) && ...
    row.NumericalFailures==0;
end

function summary=summarizeCheckpoints(tasks,archive,cfg,defaultIndex,outputDir)
records = cell(numel(tasks),1);
for k = 1:numel(tasks)
    [job,round] = archivedState(archive,tasks(k),cfg,defaultIndex);
    records{k} = loadCheckpoint(checkpointFile(outputDir,job,round,cfg),job,round,cfg);
end
rows = cellfun(@(record)record.Row,records);
states=struct2table(rows);
save(fullfile(outputDir,'diagnostics.mat'),'cfg','states','records','-v7');
summary=writeSummary(states,cfg,outputDir);
end

function summary=writeSummary(states,cfg,outputDir)
assert(height(states)==numel(cfg.dataFiles)*cfg.rounds*cfg.numRepeats, ...
    'RQ4:Incomplete','Expected all updated information states.');
states=sortrows(states,{'Dataset','Judgments','Repeat'});
groups = cell(numel(cfg.dataFiles)*cfg.rounds,1);
k = 0;
for d = 1:numel(cfg.dataFiles)
    [~,dataset] = fileparts(cfg.dataFiles{d});
    for round = 1:cfg.rounds
        judgments = round*cfg.batchSize;
        selected = states(states.Dataset==dataset & states.Judgments==judgments,:);
        expected = cfg.numRepeats;
        assert(height(selected)==expected && numel(unique(selected.Repeat))==expected, ...
            'RQ4:Group','Unexpected number of distinct repeats for %s after %d judgments.',dataset,judgments);
        passed = nnz(selected.ScreenPass);
        k = k+1;
        groups{k} = struct('Dataset',string(dataset),'Judgments',judgments,'States',height(selected), ...
            'MaxRhat',max(selected.MaxRhat,[],'omitnan'), ...
            'MinBulkESS',min(selected.MinBulkESS,[],'omitnan'), ...
            'MinTailESS',min(selected.MinTailESS,[],'omitnan'), ...
            'MaxSupportRhat',max(selected.MaxSupportRhat,[],'omitnan'), ...
            'MinSupportESS',min(selected.MinSupportESS,[],'omitnan'), ...
            'MaxSupportMCSE',max(selected.MaxSupportMCSE,[],'omitnan'), ...
            'PassingStates',passed,'PassPercent',100*passed/height(selected), ...
            'NumericalFailures',sum(selected.NumericalFailures), ...
            'ConstantSupportCells',sum(selected.ConstantSupportCells));
    end
end
summary = struct2table(vertcat(groups{:}));
writetable(states,fullfile(outputDir,'state_diagnostics.csv'));
writetable(summary,fullfile(outputDir,'summary.csv'));
disp(summary);
end

function [job,round] = archivedState(archive,task,cfg,defaultIndex)
jobIndex = ceil(task/cfg.rounds);
round = mod(task-1,cfg.rounds)+1;
experiment = archive.jobs{jobIndex}.Experiments{defaultIndex};
job = experiment.Job;
assert(job.Success && numel(job.QueryIDs)==cfg.rounds && ...
    all(cellfun(@numel,job.QueryIDs)==cfg.batchSize) && ...
    numel(job.StateSeeds)==cfg.rounds+1,'RQ4:ArchivedRun','An archived default run is incomplete.');
end

function identity = stateIdentity(job,round,cfg)
identity = struct('Dataset',job.Dataset,'Repeat',job.Repeat,'Judgments',round*cfg.batchSize, ...
    'ReferenceIDs',job.ReferenceIDs,'InitialPoolIDs',job.PoolIDs,'TestIDs',job.TestIDs, ...
    'QueryIDs',{job.QueryIDs(1:round)},'ChainSeeds',job.StateSeeds{round+1}, ...
    'ExpectedOMAE',job.OMAE(round),'Configuration',cfg);
end

function path = checkpointFile(outputDir,job,round,cfg)
path = fullfile(outputDir,sprintf('state_%s_%02d_%02d.mat',job.Dataset,job.Repeat,round*cfg.batchSize));
end

function record = loadCheckpoint(path,job,round,cfg)
saved = load(path,'record');
record = saved.record;
assert(isequal(record.Identity,stateIdentity(job,round,cfg)), ...
    'RQ4:Checkpoint','Checkpoint %s does not match the archived state and diagnostic protocol.',path);
end

function saveCheckpoint(path,outputDir,record)
temporary = [tempname(outputDir),'.mat'];
save(temporary,'record','-v7');
options = javaArray('java.nio.file.CopyOption',1);
options(1) = javaMethod('valueOf','java.nio.file.StandardCopyOption','ATOMIC_MOVE');
staged = javaObject('java.io.File',temporary);
destination = javaObject('java.io.File',path);
javaMethod('move','java.nio.file.Files',staged.toPath(),destination.toPath(),options);
end

function prepareKernels(sourceDir,kernelDir)
% Expose the unchanged established sampler and diagnostic routines. Their
% local functions otherwise cannot be called from this experiment.
samplingSource = fileread(fullfile(sourceDir,'RQ1_Configuration_Selection.m'));
samplingFunctions = extractAfter(samplingSource,'%% Configurations');
samplingWrapper = [ ...
    "function routines = RQ4UpdatedSamplingKernel"; ...
    "routines = struct('ReadData',@readData,'KeySeed',@keySeed,'MakeRegion',@makeRegion, ..."; ...
    "    'MakeStarts',@makeStarts,'Prepare',@preparePreconditioner,'Sample',@sampleChain);"; ...
    "end"];
writeKernel(fullfile(kernelDir,'RQ4UpdatedSamplingKernel.m'),samplingWrapper,samplingFunctions);

diagnosticSource = fileread(fullfile(sourceDir,'RQ4_Diagnostics_Nine.m'));
start = strfind(diagnosticSource,'function job=evaluateLight');
assert(isscalar(start),'RQ4:DiagnosticSource','Expected one existing diagnostic evaluator.');
diagnosticWrapper = ["function evaluate = RQ4UpdatedDiagnosticKernel"; "evaluate = @evaluateLight;"; "end"];
writeKernel(fullfile(kernelDir,'RQ4UpdatedDiagnosticKernel.m'),diagnosticWrapper,diagnosticSource(start:end));
end

function writeKernel(path,wrapper,functions)
fid = fopen(path,'w');
assert(fid>0,'RQ4:Kernel','Could not write the isolated kernel.');
closer = onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',wrapper);
fprintf(fid,'%s\n',functions);
end

function removeKernels(kernelDir)
clear RQ4UpdatedSamplingKernel RQ4UpdatedDiagnosticKernel
if contains(path,[kernelDir,pathsep]) || endsWith(path,kernelDir), rmpath(kernelDir); end
rmdir(kernelDir,'s');
end
